import math
import random
import os
import pandas as pd
import numpy as np
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Flask is running on: {device}")

# -------------------------
# PyTorch Tabular Dataset
# -------------------------
class TabularDataset(Dataset):
    def __init__(self, df, sparse_feats: List[str], dense_feats: List[str], target: str):
        self.sparse = df[sparse_feats].values.astype(np.int64)
        self.dense  = df[dense_feats].values.astype(np.float32)
        self.y      = df[target].values.astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            'sparse': torch.tensor(self.sparse[idx], dtype=torch.long),
            'dense':  torch.tensor(self.dense[idx],  dtype=torch.float32),
            'y':      torch.tensor(self.y[idx],      dtype=torch.float32)
        }

# -------------------------
# Model Architecture
# -------------------------
class QuantumEmbedding(nn.Module):
    def __init__(self, vocab_sizes: List[int], embedding_dim=32, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_sparse = len(vocab_sizes)
        self.num_dense = None
        self.sparse_embs = nn.ModuleList([nn.Embedding(v, embedding_dim) for v in vocab_sizes])
        self.dense_proj = None
        self.phase = nn.Parameter(torch.randn(len(vocab_sizes), embedding_dim) * 0.01)
        self.dense_phase = None
        self.dropout = nn.Dropout(dropout)

        for emb in self.sparse_embs:
            nn.init.xavier_uniform_(emb.weight)

    def build_dense(self, num_dense):
        self.num_dense = num_dense
        self.dense_proj = nn.ModuleList([nn.Linear(1, self.embedding_dim) for _ in range(num_dense)])
        self.dense_phase = nn.Parameter(torch.randn(num_dense, self.embedding_dim) * 0.01)
        for lin in self.dense_proj:
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, sparse_x: torch.LongTensor, dense_x: torch.FloatTensor):
        sparse_embs = []
        for i, emb in enumerate(self.sparse_embs):
            e = emb(sparse_x[:, i])
            phase = torch.tanh(self.phase[i]).unsqueeze(0) * math.pi
            e_rot = torch.roll(e, shifts=1, dims=-1)
            e_q = e * torch.cos(phase) + e_rot * torch.sin(phase)
            sparse_embs.append(e_q.unsqueeze(1))
        sparse_embs = torch.cat(sparse_embs, dim=1)

        dense_embs = []
        for i, lin in enumerate(self.dense_proj):
            d = dense_x[:, i].unsqueeze(-1)
            e = lin(d)
            phase = torch.tanh(self.dense_phase[i]).unsqueeze(0) * math.pi
            e_rot = torch.roll(e, shifts=1, dims=-1)
            e_q = e * torch.cos(phase) + e_rot * torch.sin(phase)
            dense_embs.append(e_q.unsqueeze(1))
        dense_embs = torch.cat(dense_embs, dim=1)

        return torch.cat([sparse_embs, dense_embs], dim=1)

class MoE_Gate(nn.Module):
    def __init__(self, input_dim, num_experts=3, expert_dim=128, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(expert_dim, expert_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(expert_dim // 2, 1),
            ) for _ in range(num_experts)
        ])

        self.gate = nn.Sequential(
            nn.Linear(input_dim, num_experts),
            nn.Softmax(dim=-1)
        )

        for ex in self.experts:
            for m in ex:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        gate_scores = self.gate(x)
        expert_logits = torch.cat([e(x) for e in self.experts], dim=1)
        out = torch.sum(gate_scores * expert_logits, dim=1, keepdim=True)
        return torch.sigmoid(out).squeeze(-1)

class LowRankLinear(nn.Module):
    def __init__(self, in_features, out_features, rank):
        super().__init__()
        self.A = nn.Linear(in_features, rank, bias=False)
        self.B = nn.Linear(rank, out_features, bias=True)
        nn.init.xavier_uniform_(self.A.weight)
        nn.init.xavier_uniform_(self.B.weight)
        nn.init.zeros_(self.B.bias)

    def forward(self, x):
        return self.B(self.A(x))

class SelfAttentionBlock(nn.Module):
    def __init__(self, emb_dim, num_heads=2, rank=32, dropout=0.1, scaling_method='default'):
        super().__init__()
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.scaling_method = scaling_method

        if rank is None:
            rank = emb_dim // 2

        self.q = LowRankLinear(emb_dim, emb_dim, rank)
        self.k = LowRankLinear(emb_dim, emb_dim, rank)
        self.v = LowRankLinear(emb_dim, emb_dim, rank)

    def forward(self, x):
        B, N, D = x.shape
        Q = self.q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1))
        attn_scores = self._scale_attention(attn_scores)
        attn = torch.softmax(attn_scores, dim=-1)

        out = torch.matmul(attn, V)
        return out.transpose(1, 2).contiguous().view(B, N, D)

    def _scale_attention(self, attn_scores):
        if self.scaling_method == 'default':
            return attn_scores / (self.head_dim ** 0.5)
        elif self.scaling_method == 'none':
            return attn_scores
        else:
            return attn_scores / (self.head_dim ** 0.5)

class CrossNet(nn.Module):
    def __init__(self, num_fields: int, embedding_dim: int, num_layers: int = 2):
        super().__init__()
        self.M = num_fields * embedding_dim
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim
        self.num_fields = num_fields

        self.weights = nn.ParameterList([
            nn.Parameter(torch.empty(self.M, self.M)) for _ in range(num_layers)
        ])
        self.biases = nn.ParameterList([
            nn.Parameter(torch.zeros(self.M)) for _ in range(num_layers)
        ])
        for w in self.weights:
            nn.init.xavier_uniform_(w)

    def forward(self, x: torch.Tensor, x_anchor: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x_flat = x.reshape(B, self.M)
        anchor_flat = x_anchor.reshape(B, self.M)

        out = x_flat
        for w, b in zip(self.weights, self.biases):
            out = anchor_flat * (out @ w + b) + out

        return out.view(B, self.num_fields, self.embedding_dim)

class QuantumDCNAutoInt_v2(nn.Module):
    def __init__(self, vocab_sizes: List[int], num_dense: int,
                 embedding_dim: int = 32, num_heads: int = 2,
                 dropout: float = 0.1, moe_experts: int = 3,
                 num_blocks: int = 4, cross_layers: int = 2,
                 cross_anchor: str = 'curr'):
        super().__init__()
        self.num_sparse = len(vocab_sizes)
        self.num_dense = num_dense
        self.num_features = self.num_sparse + self.num_dense
        self.emb_dim = embedding_dim
        self.num_blocks = num_blocks
        self.cross_anchor = cross_anchor

        self.embedding = QuantumEmbedding(vocab_sizes, embedding_dim, dropout)
        self.embedding.build_dense(num_dense)

        self.attentions = SelfAttentionBlock(embedding_dim, num_heads=num_heads, dropout=dropout)

        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embedding_dim, 16),
                nn.ReLU(),
                nn.Linear(16, 8),
                nn.ReLU(),
                nn.Linear(8, embedding_dim),
                nn.ReLU()
            )
            for _ in range(num_blocks)
        ])

        self.cross_nets = nn.ModuleList([
            CrossNet(num_fields=self.num_features,
                     embedding_dim=embedding_dim,
                     num_layers=cross_layers)
            for _ in range(num_blocks)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(embedding_dim)
            for _ in range(num_blocks)
        ])

        self.moes = MoE_Gate(embedding_dim, num_experts=moe_experts)

        assert embedding_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.attn_res_norm_main = nn.RMSNorm(embedding_dim)
        self.attn_res_q = nn.Linear(embedding_dim, embedding_dim)
        self.attn_res_k = nn.Linear(embedding_dim, embedding_dim)
        self.attn_res_v = nn.Linear(embedding_dim, embedding_dim)

    def attn_res_3d(self, curr_x, reps):
        B, N, D = curr_x.shape
        S = len(reps)

        history = torch.stack(reps, dim=2)
        curr_x_n = self.attn_res_norm_main(curr_x)
        hist_n = self.attn_res_norm_main(history)

        H, Hd = self.num_heads, self.head_dim

        Q = self.attn_res_q(curr_x_n).view(B, N, H, Hd).transpose(1, 2)
        K = self.attn_res_k(hist_n).view(B, N, S, H, Hd).permute(0, 3, 1, 2, 4)
        V = self.attn_res_v(hist_n).view(B, N, S, H, Hd).permute(0, 3, 1, 2, 4)

        logits = torch.einsum('bhnd,bhnsd->bhns', Q, K) / math.sqrt(Hd)
        attn = torch.softmax(logits, dim=-1)
        context = torch.einsum('bhns,bhnsd->bhnd', attn, V)
        return context.transpose(1, 2).contiguous().view(B, N, D)

    def forward(self, sparse_x, dense_x, return_reps=False):
        x0 = self.embedding(sparse_x, dense_x)
        main_reps = [x0]
        curr_x = x0

        for i in range(self.num_blocks):
            if i == 0:
                attn_out = self.attentions(x0)
                mlp_out = curr_x + self.mlps[i](attn_out)
                cross_out1 = self.cross_nets[i](x=mlp_out, x_anchor=x0)
                cross_out = self.cross_nets[i](x=cross_out1, x_anchor=mlp_out)
            else:
                base_x = self.attn_res_3d(curr_x, main_reps)
                mlp_out = curr_x + self.mlps[i](base_x)
                cross_out1 = self.cross_nets[i](mlp_out, x_anchor=x0)
                cross_out = self.cross_nets[i](x=cross_out1, x_anchor=mlp_out)

            combined = cross_out
            normed = self.norms[i](combined)
            main_reps.append(normed)
            curr_x = normed

        pooled = curr_x.mean(dim=1)
        moe_out = self.moes(pooled)

        return moe_out, []
