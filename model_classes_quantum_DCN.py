# avazu_quantum_dcn_autoint_fixed.py
# Corrected version: proper sparse/dense split (hour as dense, is_weekend as sparse)

import math
from typing import List
import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Flask is running on: {device}")

# -------------------------
# Model components
# -------------------------

# -------------------------
# Model building blocks
# -------------------------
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
        self.phase = nn.Parameter(torch.randn(len(vocab_sizes), embedding_dim) * 0.05)  # per-sparse feature
        self.dense_phase = None
        self.dropout = nn.Dropout(dropout)

        for emb in self.sparse_embs:
            nn.init.xavier_uniform_(emb.weight)

    def build_dense(self, num_dense):
        self.num_dense = num_dense
        self.dense_proj = nn.ModuleList([nn.Linear(1, self.embedding_dim) for _ in range(num_dense)])
        self.dense_phase = nn.Parameter(torch.randn(num_dense, self.embedding_dim) * 0.05)
        for lin in self.dense_proj:
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, sparse_x: torch.LongTensor, dense_x: torch.FloatTensor):
        # sparse_x: (B, num_sparse)
        # dense_x: (B, num_dense)
        B = sparse_x.size(0)
        sparse_embs = []
        for i, emb in enumerate(self.sparse_embs):
            e = emb(sparse_x[:, i])  # (B, emb_dim)
            phase = torch.tanh(self.phase[i]).unsqueeze(0) * math.pi  # bounded phases
            # rotate via roll (simple quadrature)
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

        out = torch.cat([sparse_embs, dense_embs], dim=1)  # (B, num_features, emb_dim)
        return self.dropout(out)


class InteractionLayer(nn.Module):
    """
    Interaction layer that performs quadratic self-interaction for each feature.
    Each feature interacts with itself: x_i * x_i
    """
    def __init__(self, num_features, emb_dim, hidden_dim=None, dropout=0.1):
        super().__init__()
        self.num_features = num_features
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim or emb_dim

        self.proj = nn.Sequential(
            nn.Linear(emb_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, emb_dim)
        )

        for m in self.proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (B, num_features, emb_dim)

        # Quadratic self-interaction: each feature multiplied by itself
        interacted = x * x  # (B, N, D)

        # Project and return
        out = self.proj(interacted)
        return out


class SelfAttentionBlock(nn.Module):
    """
    Multi-head self-attention block applied across features (sequence length = num_features)
    Returns per-feature embeddings (B, N, D)
    """
    def __init__(self, emb_dim, num_heads=2, dropout=0.1):
        super().__init__()
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.q = nn.Linear(emb_dim, emb_dim)
        self.k = nn.Linear(emb_dim, emb_dim)
        self.v = nn.Linear(emb_dim, emb_dim)
        self.out = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
        for m in [self.q, self.k, self.v, self.out]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (B, N, D)
        B, N, D = x.shape
        Q = self.q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, N, Hd)
        K = self.k(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, H, N, N)
        attn = torch.softmax(attn_scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)  # (B, H, N, Hd)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out(out)
        return out


class MoE_Gate(nn.Module):
    """
    Simple Mixture of Experts gating. Input: pooled embedding (B, D).
    Output: fused embedding (B, D).
    """
    def __init__(self, input_dim, num_experts=3, expert_dim=64, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_dim),
                nn.GELU(),
                nn.Linear(expert_dim, input_dim),
                nn.Dropout(dropout)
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
        # x: (B, D)
        gate_scores = self.gate(x)  # (B, num_experts)
        expert_outs = torch.stack([e(x) for e in self.experts], dim=1)  # (B, E, D)
        out = torch.sum(gate_scores.unsqueeze(-1) * expert_outs, dim=1)  # (B, D)
        return out


class QuantumDCNAutoInt_v2(nn.Module):
    """
    Architecture requested (Generalized to N blocks):
    emb -> quantum_emb

    Loop for N blocks:
        1. (interaction, attention) in parallel
        2. AttnRes base = Attention over all previous main sequence outputs
        3. norm(AttnRes_base + inter + attn) -> main_sequence_out
        4. pooled = mean(main_sequence_out)
        5. MoE(pooled) -> moe_out

    Final:
        AttnRes fusion of all moe_outs -> prediction
    """
    def __init__(self, vocab_sizes: List[int], num_dense: int, embedding_dim=32,
                 num_heads=2, dropout=0.1, moe_experts=3, num_blocks=8):
        super().__init__()
        self.num_sparse = len(vocab_sizes)
        self.num_dense = num_dense
        self.num_features = self.num_sparse + self.num_dense
        self.emb_dim = embedding_dim
        self.num_blocks = num_blocks

        self.embedding = QuantumEmbedding(vocab_sizes, embedding_dim, dropout)
        self.embedding.build_dense(num_dense)

        # Build custom blocks dynamically
        self.interactions = nn.ModuleList([
            InteractionLayer(self.num_features, embedding_dim, dropout=dropout)
            for _ in range(num_blocks)
        ])
        self.attentions = nn.ModuleList([
            SelfAttentionBlock(embedding_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_blocks)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm([self.num_features, embedding_dim])
            for _ in range(num_blocks)
        ])

        # Notice: MoE expects 2D inputs again, just like your baseline!
        self.moes = nn.ModuleList([
            MoE_Gate(embedding_dim, num_experts=moe_experts)
            for _ in range(num_blocks)
        ])

        # --- AttnRes Parameters ---
        # 1. To replace the residual `+` in the 3D main sequence
        self.attn_res_queries_main = nn.Parameter(torch.zeros(num_blocks, embedding_dim))
        self.attn_res_norm_main = nn.RMSNorm(embedding_dim)

        # 2. To replace the final `moe1 + moe2` accumulation
        self.attn_res_query_final = nn.Parameter(torch.zeros(embedding_dim))
        self.attn_res_norm_moe = nn.RMSNorm(embedding_dim)

        # Final classifier
        self.classifier = nn.Sequential(
                    nn.Linear(embedding_dim, 264),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(264, 128),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(dropout),

                    nn.Linear(64, 1),

                )



        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        self.to(device) # Uncomment if device is globally defined

    def _attn_res_3d(self, query_vec, reps):
        """Attends over the (B, N, D) main sequence history"""
        # reps: List of S tensors, each (B, N, D)
        V = torch.stack(reps, dim=2)                          # (B, N, S, D)
        K = self.attn_res_norm_main(V)                        # (B, N, S, D)
        # Dot product pseudo-query (D,) with Keys
        logits = torch.einsum('d, bnsd -> bns', query_vec, K)
        weights = torch.softmax(logits, dim=-1)               # (B, N, S)
        out = torch.einsum('bns, bnsd -> bnd', weights, V)    # (B, N, D)
        return out

    def _attn_res_2d(self, query_vec, reps):
        """Attends over the (B, D) MoE sequence history"""
        # reps: List of S tensors, each (B, D)
        V = torch.stack(reps, dim=1)                          # (B, S, D)
        K = self.attn_res_norm_moe(V)                         # (B, S, D)
        # Dot product pseudo-query (D,) with Keys
        logits = torch.einsum('d, bsd -> bs', query_vec, K)
        weights = torch.softmax(logits, dim=-1)               # (B, S)
        out = torch.einsum('bs, bsd -> bd', weights, V)       # (B, D)
        return out

    def forward(self, sparse_x, dense_x,return_reps=False):
        x0 = self.embedding(sparse_x, dense_x)  # (B, N, D)
        B, N, D = x0.shape

        main_reps = [x0]  # Tracks (B, N, D) tensors
        moe_reps = []     # Tracks (B, D) tensors

        curr_x = x0

        for i in range(self.num_blocks):
            # --- 1. Parallel branches ---
            inter_out = self.interactions[i](curr_x)  # (B, N, D)
            attn_out = self.attentions[i](curr_x)     # (B, N, D)

            # --- 2. AttnRes Substitution ---
            if i == 0:
                # Block 1: Base is just the raw embedding
                base_x = x0
            else:
                # Block > 1: Base is the AttnRes over all previous block outputs
                w_l = self.attn_res_queries_main[i]
                base_x = self._attn_res_3d(w_l, main_reps)

            # Combine: Replaces `input + inter + attn`
            combined = base_x + inter_out + attn_out

            # --- 3. Norm and prepare for next layer ---
            normed = self.norms[i](combined)          # (B, N, D)
            main_reps.append(normed)
            curr_x = normed                           # Input for next block

            # --- 4. MoE Sequence (Pool -> MoE) ---
            pooled = normed.mean(dim=1)               # (B, D)
            moe_out = self.moes[i](pooled)            # (B, D)
            moe_reps.append(moe_out)

        # --- 5. Final Aggregation ---
        # Replaces `moe1_out + moe2_out` with AttnRes fusion
        w_final = self.attn_res_query_final
        final_feat = self._attn_res_2d(w_final, moe_reps) # (B, D)

        output = self.classifier(final_feat).squeeze(-1)  # (B,)
        if return_reps:
          return output, moe_reps
        return output, []
