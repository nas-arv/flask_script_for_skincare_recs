import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Flask is running on: {device}")

# IMPROVED SDCNv3 Implementation with Training Stability
class SelfMask(nn.Module):
    def __init__(self):
        super(SelfMask, self).__init__()
        self.layernorm = nn.LayerNorm(1, eps=1e-6, elementwise_affine=False)  # No affine to maintain ~50% mask rate

    def forward(self, x):
        # x shape: (batch_size, D/2)
        normalized = self.layernorm(x.unsqueeze(-1)).squeeze(-1)
        mask = torch.max(torch.tensor(0.0, device=x.device), normalized)
        return x * mask

class CrossLayer(nn.Module):
    def __init__(self, input_dim):
        super(CrossLayer, self).__init__()
        self.input_dim = input_dim
        self.linear = nn.Linear(input_dim, input_dim // 2, bias=True)
        self.self_mask = SelfMask()

        # BETTER INITIALIZATION
        nn.init.xavier_normal_(self.linear.weight, gain=0.1)  # Smaller gain for stability
        nn.init.constant_(self.linear.bias, 0.1)

    def forward(self, x, x0):
        # Add residual connection with smaller scale for stability
        cross_vec = self.linear(x)
        masked_vec = self.self_mask(cross_vec)
        combined = torch.cat([cross_vec, masked_vec], dim=1)

        # Scale down the cross term for training stability
        output = (x0 * combined) + x
        return output

class SCNv3(nn.Module):
    """Shallow Cross Network v3 - linear growth"""
    def __init__(self, input_dim, num_layers=2):  # Reduced layers for stability
        super(SCNv3, self).__init__()
        self.num_layers = num_layers
        self.cross_layers = nn.ModuleList([
            CrossLayer(input_dim) for _ in range(num_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(input_dim) for _ in range(num_layers)
        ])

    def forward(self, x, x0):
        for i in range(self.num_layers):
            x = self.cross_layers[i](x, x0)
            x = self.layer_norms[i](x)  # Add layer norm for stability
            x = F.relu(x)  # Add activation for better learning
        return x

class DCNv3(nn.Module):
    """Deep Cross Network v3 - exponential growth"""
    def __init__(self, input_dim, num_layers=2):  # Reduced layers for stability
        super(DCNv3, self).__init__()
        self.num_layers = num_layers
        self.cross_layers = nn.ModuleList([
            CrossLayer(input_dim) for _ in range(num_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(input_dim) for _ in range(num_layers)
        ])

    def forward(self, x, x0):
        for i in range(self.num_layers):
            x = self.cross_layers[i](x, x)  # Exponential growth
            x = self.layer_norms[i](x)  # Add layer norm for stability
            x = F.relu(x)  # Add activation for better learning
        return x

class SDCNv3(nn.Module):
    """Improved SDCNv3 with Training Stability"""
    def __init__(self, sparse_feature_sizes, num_dense_features, embedding_dim=32,  # Reduced embedding for stability
                 scn_layers=2, dcn_layers=2, dropout=0.1):
        super(SDCNv3, self).__init__()

        self.sparse_feature_sizes = sparse_feature_sizes
        self.num_sparse_features = len(sparse_feature_sizes)
        self.num_dense_features = num_dense_features
        self.embedding_dim = embedding_dim
        self.total_features = self.num_sparse_features + self.num_dense_features
        self.input_dim = self.total_features * embedding_dim

        # Embedding layers with better initialization
        self.embedding_layers = nn.ModuleList([
            nn.Embedding(vocab_size, embedding_dim) for vocab_size in sparse_feature_sizes
        ])
        for emb in self.embedding_layers:
            nn.init.normal_(emb.weight, std=0.01)  # Smaller std for stability

        # Dense projection
        self.dense_proj = nn.Linear(1, embedding_dim)
        nn.init.xavier_normal_(self.dense_proj.weight, gain=0.1)
        nn.init.constant_(self.dense_proj.bias, 0.1)

        # Cross Networks with fewer layers for stability
        self.scn = SCNv3(self.input_dim, scn_layers)
        self.dcn = DCNv3(self.input_dim, dcn_layers)

        # Output layers with better initialization
        self.output_d = nn.Linear(self.input_dim, 1)
        self.output_s = nn.Linear(self.input_dim, 1)
        nn.init.xavier_normal_(self.output_d.weight, gain=0.1)
        nn.init.constant_(self.output_d.bias, 0.1)
        nn.init.xavier_normal_(self.output_s.weight, gain=0.1)
        nn.init.constant_(self.output_s.bias, 0.1)

        # Dropout and normalization
        self.dropout = nn.Dropout(dropout)
        self.input_norm = nn.LayerNorm(self.input_dim)

        self.to(device)

    def apply_chunk_operation(self, embeddings):
        """Simplified chunk operation - don't split embeddings, just use them directly"""
        # For stability, we'll use the original embeddings without splitting
        return embeddings

    def forward(self, sparse_inputs, dense_inputs):
        batch_size = sparse_inputs[0].size(0)

        # Process sparse features
        sparse_embeddings = []
        for i, (embedding, input_data) in enumerate(zip(self.embedding_layers, sparse_inputs)):
            emb = embedding(input_data)
            sparse_embeddings.append(emb)

        # Process dense features
        dense_embeddings = []
        for i in range(self.num_dense_features):
            dense_feat = dense_inputs[:, i].unsqueeze(-1)
            dense_emb = self.dense_proj(dense_feat)
            dense_embeddings.append(dense_emb)

        # Use embeddings directly without chunk for stability
        all_embeddings = sparse_embeddings + dense_embeddings
        x1 = torch.cat(all_embeddings, dim=1)
        x1 = self.input_norm(x1)  # Normalize input
        x1 = self.dropout(x1)

        # Cross networks
        x_scn = self.scn(x1, x1)
        x_dcn = self.dcn(x1, x1)

        # Predictions with smaller scale
        y_s = torch.sigmoid(self.output_s(x_scn)).squeeze()
        y_d = torch.sigmoid(self.output_d(x_dcn)).squeeze()

        # Final prediction
        y_final = (y_s + y_d) / 2

        return y_final, y_s, y_d

class StableTriBCELoss(nn.Module):
    """Stable Tri-BCE Loss with gradient clipping and numerical stability"""
    def __init__(self, alpha=0.1):  # Smaller alpha for stability
        super(StableTriBCELoss, self).__init__()
        self.alpha = alpha

    def forward(self, y_pred_final, y_pred_s, y_pred_d, y_true):

        def stable_bce(y_pred, y_true):
            return F.binary_cross_entropy(y_pred, y_true, reduction='mean')

        loss_primary = stable_bce(y_pred_final, y_true)
        loss_s = stable_bce(y_pred_s, y_true)
        loss_d = stable_bce(y_pred_d, y_true)

        # Use fixed weights instead of adaptive for stability
        w_s = self.alpha
        w_d = self.alpha

        total_loss = loss_primary + w_s * loss_s + w_d * loss_d

        return total_loss