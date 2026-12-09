import math
import numpy as np
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import Dataset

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

# =========================================================================
# Model building blocks (identical to the Criteo PHDC-Net script)
# =========================================================================
class QuantumEmbedding(nn.Module):
    """
    Stable quantum-inspired embedding:
    - Sparse features: embedding tables
    - Dense features: linear projection
    - Apply learnable phase rotation on each feature embedding:
        out = emb * cos(phase) + rotate(emb) * sin(phase)
    rotate(emb) is a simple channel permutation (roll) which acts like quadrature component.
    """
    def __init__(self, vocab_sizes: List[int], embedding_dim=32, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_sparse = len(vocab_sizes)
        self.num_dense = None  # set later
        self.sparse_embs = nn.ModuleList([nn.Embedding(v, embedding_dim) for v in vocab_sizes])
        self.dense_proj = None
        self.phase = nn.Parameter(torch.randn(len(vocab_sizes), embedding_dim) * 0.01)  # per-sparse feature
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
        # sparse_x: (B, num_sparse)
        # dense_x: (B, num_dense)
        sparse_embs = []
        for i, emb in enumerate(self.sparse_embs):
            e = emb(sparse_x[:, i])  # (B, emb_dim)
            phase = torch.tanh(self.phase[i]).unsqueeze(0) * math.pi  # bounded phases
            e_rot = torch.roll(e, shifts=1, dims=-1)
            e_q = e * torch.cos(phase) + e_rot * torch.sin(phase)
            sparse_embs.append(e_q.unsqueeze(1))
        sparse_embs = torch.cat(sparse_embs, dim=1)  # (B, num_sparse, emb_dim)

        dense_embs = []
        for i, lin in enumerate(self.dense_proj):
            d = dense_x[:, i].unsqueeze(-1)  # (B,1)
            e = lin(d)  # (B, emb_dim)
            phase = torch.tanh(self.dense_phase[i]).unsqueeze(0) * math.pi
            e_rot = torch.roll(e, shifts=1, dims=-1)
            e_q = e * torch.cos(phase) + e_rot * torch.sin(phase)
            dense_embs.append(e_q.unsqueeze(1))
        dense_embs = torch.cat(dense_embs, dim=1)  # (B, num_dense, emb_dim)

        return torch.cat([sparse_embs, dense_embs], dim=1)  # (B, num_features, emb_dim)


class MoE_Gate(nn.Module):
    """
    Mixture of Experts as final layer.
    Each expert outputs a single logit; the gate combines them via weighted sum.
    """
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
        gate_scores = self.gate(x)                                          # (B, E)
        expert_logits = torch.cat([e(x) for e in self.experts], dim=1)      # (B, E)
        out = torch.sum(gate_scores * expert_logits, dim=1, keepdim=True)   # (B, 1)
        return torch.sigmoid(out).squeeze(-1)                               # (B,)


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
        """
        Options: 'default', 'none', 'fixed', 'learned', 'temperature', 'log', 'max',
                 'softmax_plus', 'gumbel', 'adaptive', 'sqrt_sequence', 'cosine'
        """
        if self.scaling_method == 'default':
            return attn_scores / (self.head_dim ** 0.5)

        elif self.scaling_method == 'none':
            return attn_scores

        elif self.scaling_method == 'fixed':
            if not hasattr(self, 'scale_factor'):
                self.scale_factor = 0.1
            return attn_scores * self.scale_factor

        elif self.scaling_method == 'learned':
            if not hasattr(self, 'learned_scale'):
                self.learned_scale = nn.Parameter(torch.tensor(1.0))
            return attn_scores / (self.head_dim ** self.learned_scale)

        elif self.scaling_method == 'temperature':
            if not hasattr(self, 'temperature'):
                self.temperature = nn.Parameter(torch.tensor(1.0))
            return attn_scores / self.temperature.clamp(min=0.1)

        elif self.scaling_method == 'log':
            return torch.sign(attn_scores) * torch.log1p(torch.abs(attn_scores))

        elif self.scaling_method == 'max':
            max_vals = attn_scores.max(dim=-1, keepdim=True)[0]
            max_vals = max_vals.max(dim=-2, keepdim=True)[0]
            return attn_scores / (max_vals + 1e-8)

        elif self.scaling_method == 'softmax_plus':
            if not hasattr(self, 'softmax_beta'):
                self.softmax_beta = nn.Parameter(torch.tensor(1.0))
            probs = torch.softmax(attn_scores, dim=-1)
            return attn_scores * (probs ** self.softmax_beta).detach()

        elif self.scaling_method == 'gumbel':
            if not hasattr(self, 'gumbel_temp'):
                self.gumbel_temp = nn.Parameter(torch.tensor(1.0))
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(attn_scores) + 1e-8) + 1e-8)
            return (attn_scores + gumbel_noise) / self.gumbel_temp.clamp(min=0.1)

        elif self.scaling_method == 'adaptive':
            B, H, N, _ = attn_scores.shape
            adaptive_scale = torch.log(torch.tensor(N, device=attn_scores.device))
            return attn_scores / adaptive_scale

        elif self.scaling_method == 'sqrt_sequence':
            B, H, N, _ = attn_scores.shape
            return attn_scores / (N ** 0.5)

        elif self.scaling_method == 'cosine':
            return attn_scores / (self.head_dim ** 0.5)  # Placeholder for cosine

        else:
            raise ValueError(f"Unknown scaling_method: {self.scaling_method}")


class CrossNet(nn.Module):
    """
    Cross network on the field tensor (B, N, D), with optional heads and optional low rank.
        x_{l+1} = x_anchor * (W_l x_l + b_l) + x_l

      heads = 1, rank = None : original PHDC-Net cross net. The fields are flattened to
                               M = N * D values and W_l is a dense M x M matrix.
      heads = H              : FCN-style multi-head crossing. Every field embedding is split
                               into H chunks of D/H values; head h gathers chunk h of all N
                               fields into a vector of m = M/H values. One m x m matrix per
                               layer is shared by all heads.
      rank = r               : W_l is factorised as U_l V_l (U_l: m x r, V_l: r x m).
    """
    def __init__(self, num_fields: int, embedding_dim: int, num_layers: int = 2,
                 heads: int = 1, rank=None):
        super().__init__()
        assert embedding_dim % heads == 0, "embedding_dim must be divisible by heads"
        self.M             = num_fields * embedding_dim
        self.num_layers    = num_layers
        self.embedding_dim = embedding_dim
        self.num_fields    = num_fields
        self.heads         = heads
        self.rank          = rank
        self.m             = self.M // heads            # values per head

        if rank is None:
            self.weights = nn.ParameterList([
                nn.Parameter(torch.empty(self.m, self.m)) for _ in range(num_layers)
            ])
        else:
            self.U = nn.ParameterList([nn.Parameter(torch.empty(self.m, rank)) for _ in range(num_layers)])
            self.V = nn.ParameterList([nn.Parameter(torch.empty(rank, self.m)) for _ in range(num_layers)])
        self.biases = nn.ParameterList([
            nn.Parameter(torch.zeros(self.m)) for _ in range(num_layers)
        ])
        if rank is None:
            for w in self.weights:
                nn.init.xavier_uniform_(w)
        else:
            for u, v in zip(self.U, self.V):
                nn.init.xavier_uniform_(u)
                nn.init.xavier_uniform_(v)

    def _split(self, t):
        B, H, N, d = t.shape[0], self.heads, self.num_fields, self.embedding_dim // self.heads
        if H == 1:
            return t.reshape(B, self.M)                                       # (B, M)
        return t.reshape(B, N, H, d).transpose(1, 2).reshape(B, H, self.m)    # (B, H, m)

    def forward(self, x: torch.Tensor, x_anchor: torch.Tensor) -> torch.Tensor:
        """x, x_anchor: (B, N, D). Returns (B, N, D)."""
        B, H, N, d = x.shape[0], self.heads, self.num_fields, self.embedding_dim // self.heads
        out, anchor_flat = self._split(x), self._split(x_anchor)
        for l in range(self.num_layers):
            if self.rank is None:
                proj = out @ self.weights[l]
            else:
                proj = (out @ self.U[l]) @ self.V[l]
            out = anchor_flat * (proj + self.biases[l]) + out
        if H == 1:
            return out.view(B, N, self.embedding_dim)
        return out.reshape(B, H, N, d).transpose(1, 2).reshape(B, N, self.embedding_dim)


class QuantumDCNAutoInt_v2(nn.Module):
    """
    PHDC-Net.
      X0 = phase-rotated embedding of all N fields                       (B, N, D)
      block 1 : A = SelfAttention(X0);           Xf = X0 + FFN_1(A)
      block l : A = HistoryAttention(Xf_prev | X0, X1, ..., X_{l-1});  Xf = X_{l-1} + FFN_l(A)
      every block: C = Cross_l(Xf, anchor X0); C = Cross_l(C, anchor Xf) (same weights);
                   X_l = LayerNorm_l(C), appended to the history
      prediction = MoE(mean over fields of X_L)

    Options (defaults reproduce the original architecture):
      cross_heads        heads of the cross net (1 = one dense (N*D) x (N*D) matrix per layer)
      cross_rank         rank of the cross matrices (None = full)
      attn_rank          rank of the self-attention projections (32 = embedding size)
      keep_unused_params True re-creates attn_norm and attn_res_out, which the forward pass never
                         uses; only needed to reproduce runs of the original script exactly
    """
    def __init__(self, vocab_sizes: List[int], num_dense: int,
                 embedding_dim: int = 32, num_heads: int = 2,
                 dropout: float = 0.1, moe_experts: int = 3,
                 num_blocks: int = 2, cross_layers: int = 2,
                 cross_anchor: str = 'curr',
                 cross_heads: int = 1, cross_rank=None, attn_rank: int = 32,
                 keep_unused_params: bool = False):
        super().__init__()

        self.num_sparse   = len(vocab_sizes)
        self.num_dense    = num_dense
        self.num_features = self.num_sparse + self.num_dense   # F
        self.emb_dim      = embedding_dim
        self.num_blocks   = num_blocks
        self.cross_anchor = cross_anchor

        self.embedding = QuantumEmbedding(vocab_sizes, embedding_dim, dropout)
        self.embedding.build_dense(num_dense)

        # ---- per-block modules ----
        self.attentions = SelfAttentionBlock(embedding_dim, num_heads=num_heads,
                                             rank=attn_rank, dropout=dropout)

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
                     num_layers=cross_layers,
                     heads=cross_heads,
                     rank=cross_rank)
            for _ in range(num_blocks)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(embedding_dim)
            for _ in range(num_blocks)
        ])
        if keep_unused_params:
            self.attn_norm = nn.LayerNorm(embedding_dim)          # not used in forward

        # ---- MoE output head ----
        self.moes = MoE_Gate(embedding_dim, num_experts=moe_experts)

        # ---- AttnRes parameters ----
        assert embedding_dim % num_heads == 0, \
            f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
        self.num_heads = num_heads
        self.head_dim  = embedding_dim // num_heads

        self.attn_res_norm_main = nn.RMSNorm(embedding_dim)
        self.attn_res_q         = nn.Linear(embedding_dim, embedding_dim)
        self.attn_res_k         = nn.Linear(embedding_dim, embedding_dim)
        self.attn_res_v         = nn.Linear(embedding_dim, embedding_dim)
        if keep_unused_params:
            self.attn_res_out   = nn.Linear(embedding_dim, embedding_dim)   # not used in forward

    # ------------------------------------------------------------------
    def attn_res_3d(self, curr_x, reps):
        """Attend from curr_x (B,F,D) to history list of (B,F,D). Returns (B,F,D)."""
        B, N, D = curr_x.shape
        S       = len(reps)

        history  = torch.stack(reps, dim=2)              # (B, F, S, D)
        curr_x_n = self.attn_res_norm_main(curr_x)
        hist_n   = self.attn_res_norm_main(history)

        H, Hd = self.num_heads, self.head_dim

        Q = self.attn_res_q(curr_x_n).view(B, N, H, Hd).transpose(1, 2)           # (B,H,F,Hd)
        K = self.attn_res_k(hist_n).view(B, N, S, H, Hd).permute(0, 3, 1, 2, 4)   # (B,H,F,S,Hd)
        V = self.attn_res_v(hist_n).view(B, N, S, H, Hd).permute(0, 3, 1, 2, 4)   # (B,H,F,S,Hd)

        logits  = torch.einsum('bhnd,bhnsd->bhns', Q, K) / math.sqrt(Hd)
        attn    = torch.softmax(logits, dim=-1)
        context = torch.einsum('bhns,bhnsd->bhnd', attn, V)
        return context.transpose(1, 2).contiguous().view(B, N, D)

    # ------------------------------------------------------------------
    def forward(self, sparse_x, dense_x, return_reps=False):
        x0 = self.embedding(sparse_x, dense_x)   # (B, F, D)

        main_reps = [x0]
        moe_reps  = []
        curr_x    = x0

        for i in range(self.num_blocks):
            if i == 0:
                attn_out   = self.attentions(x0)                                 # (B, F, D)
                mlp_out    = curr_x + self.mlps[i](attn_out)
                cross_out1 = self.cross_nets[i](x=mlp_out, x_anchor=x0)
                cross_out  = self.cross_nets[i](x=cross_out1, x_anchor=mlp_out)
            else:
                # query = previous block's mlp_out (pre-cross), keys/values = history
                base_x     = self.attn_res_3d(mlp_out, main_reps)
                mlp_out    = curr_x + self.mlps[i](base_x)
                cross_out1 = self.cross_nets[i](mlp_out, x_anchor=x0)
                cross_out  = self.cross_nets[i](x=cross_out1, x_anchor=mlp_out)

            normed = self.norms[i](cross_out)
            main_reps.append(normed)
            curr_x = normed

        pooled  = curr_x.mean(dim=1)    # (B, D)
        moe_out = self.moes(pooled)     # (B,)

        if return_reps:
            return moe_out, moe_reps
        return moe_out, []