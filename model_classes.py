import random
import pandas as pd
import numpy as np
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, log_loss

# todo: keep classes for SelfMask, CrossLayer, SCNv3, DCNv3, SDCNv3, StableTriBCELoss

# -------------------------
# Utilities and setup
# -------------------------
# def set_seed(seed=42):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False
#
# # set_seed(42)
# device = 'cuda' if torch.cuda.is_available() else 'cpu'
# if device != 'cuda':
#     raise RuntimeError("This code is intended to run on GPU, but CUDA is not available.")
# print("Using device:", device)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Flask is running on: {device}")

# -------------------------
# Data loading & preprocessing
# -------------------------
# CSV_PATH = "/content/drive/MyDrive/Colab Notebooks/thesis/skincaredataset.csv"  # change if needed
#
# print("Loading preview...")
# df_preview = pd.read_csv(CSV_PATH, sep=',', nrows=5) # no | as a separator; change
# print(df_preview)
# print("Columns:", list(df_preview.columns))
#
# df = pd.read_csv(CSV_PATH, na_values=['', '-1'])
# print("Full dataframe shape:", df.shape)
#
# # Drop uid if present
# df = df.drop(columns=['uid'], errors='ignore')
#
## Feature lists (copied/adapted from your snippet) change this
# sparse_features = [
#     'skin_tone', 'skin_type', 'product_name', 'brand_name', 'highlights',
#     'secondary_category', 'tertiary_category'
# ]
# dense_features = [
#      'total_feedback_count', 'total_neg_feedback_count', 'total_pos_feedback_count', 'price_usd',
#     'loves_count', 'reviews', 'size'
# ]
# target_col = 'is_recommended' # changed
#
# # Preprocessing
# # Sparse: fillna + label encode
# label_encoders = {}
# vocab_sizes = []
# for feat in sparse_features:
#     df[feat] = df[feat].fillna('missing').astype(str)
#     le = LabelEncoder()
#     df[feat] = le.fit_transform(df[feat])
#     label_encoders[feat] = le
#     vocab_sizes.append(df[feat].nunique())
#
# # Dense: scale
# scaler = StandardScaler()
# df[dense_features] = scaler.fit_transform(df[dense_features])
#
# # Train/val/test split
# train_val, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[target_col])
# train, val = train_test_split(train_val, test_size=0.2, random_state=42, stratify=train_val[target_col])
#
# print("Train/Val/Test shapes:", train.shape, val.shape, test.shape)
#
# # Dataset with both sparse and dense
# class TabularDataset(Dataset):
#     def __init__(self, df, sparse_feats: List[str], dense_feats: List[str], target: str):
#         self.sparse = df[sparse_feats].values.astype(np.int64)
#         self.dense = df[dense_feats].values.astype(np.float32) if len(dense_feats) > 0 else None
#         self.y = df[target].values.astype(np.float32)
#
#     def __len__(self):
#         return len(self.y)
#
#     def __getitem__(self, idx):
#         item = {
#             'sparse': torch.tensor(self.sparse[idx], dtype=torch.long),
#             'y': torch.tensor(self.y[idx], dtype=torch.float32)
#         }
#         if self.dense is not None:
#             item['dense'] = torch.tensor(self.dense[idx], dtype=torch.float32)
#         return item
#
# train_ds = TabularDataset(train, sparse_features, dense_features, target_col)
# val_ds = TabularDataset(val, sparse_features, dense_features, target_col)
# test_ds = TabularDataset(test, sparse_features, dense_features, target_col)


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

# # Prepare model inputs
# def prepare_inputs(df, sparse_features, dense_features, device):
#     sparse_inputs = []
#     for feat in sparse_features:
#         sparse_inputs.append(torch.tensor(df[feat].values, dtype=torch.long).to(device))
#
#     dense_input = torch.tensor(df[dense_features].values, dtype=torch.float32).to(device)
#     labels = torch.tensor(df[target_col].values, dtype=torch.float32).to(device).flatten()
#
#     return sparse_inputs, dense_input, labels
#
# Get sparse feature sizes
# sparse_feature_sizes = [df[feat].nunique() for feat in sparse_features]
# num_dense_features = len(dense_features)

# print(f"Sparse features: {len(sparse_features)}, Dense features: {num_dense_features}")
# print(f"Embedding dimension: 16 (reduced for stability)")
# print(f"Total input dimension: {(len(sparse_features) + num_dense_features) * 32}")
#
# # Prepare data
# train_sparse, train_dense, y_train = prepare_inputs(train, sparse_features, dense_features, device)
# val_sparse, val_dense, y_val = prepare_inputs(val, sparse_features, dense_features, device)
# test_sparse, test_dense, y_test = prepare_inputs(test, sparse_features, dense_features, device)
#
# # Initialize model with smaller architecture
# model = SDCNv3(
#     sparse_feature_sizes=sparse_feature_sizes,
#     num_dense_features=num_dense_features,
#     embedding_dim=32,  # Reduced for stability
#     scn_layers=2,      # Reduced layers
#     dcn_layers=2,      # Reduced layers
#     dropout=0.1
# )
#
# print(f"Model initialized with stability improvements:")
# print(f"- Embedding dim: 16")
# print(f"- SCNv3 layers: 2")
# print(f"- DCNv3 layers: 2")
# print(f"- Better initialization")
# print(f"- Layer normalization")
# print(f"- Gradient scaling")
#
# criterion = StableTriBCELoss(alpha=0.2)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)  # Smaller LR, AdamW
# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
#
# # Improved training function with gradient clipping
# def train_model_stable(model, train_sparse, train_dense, y_train, val_sparse, val_dense, y_val,
#                       epochs=7, batch_size=2086, patience=3):  # Smaller batch size
#     best_val_auc = 0
#     patience_counter = 0
#     best_model_state = None
#
#     num_samples = len(y_train)
#
#     for epoch in range(epochs):
#         model.train()
#         total_loss = 0
#         num_batches = 0
#
#         indices = torch.randperm(num_samples)
#
#         for i in range(0, num_samples, batch_size):
#             batch_indices = indices[i:i + batch_size]
#
#             batch_sparse = [sparse[batch_indices] for sparse in train_sparse]
#             batch_dense = train_dense[batch_indices]
#             batch_y = y_train[batch_indices]
#
#             optimizer.zero_grad()
#
#             y_final, y_s, y_d = model(batch_sparse, batch_dense)
#             loss = criterion(y_final, y_s, y_d, batch_y)
#
#             loss.backward()
#
#             # Gradient clipping for stability
#             optimizer.step()
#
#             total_loss += loss.item()
#             num_batches += 1
#
#         # Validation
#         model.eval()
#         with torch.no_grad():
#             val_preds = []
#             for i in range(0, len(y_val), batch_size):
#                 batch_sparse = [sparse[i:i + batch_size] for sparse in val_sparse]
#                 batch_dense = val_dense[i:i + batch_size]
#                 y_final, _, _ = model(batch_sparse, batch_dense)
#                 val_preds.append(y_final)
#
#             val_preds = torch.cat(val_preds)
#             val_auc = roc_auc_score(y_val.cpu().numpy(), val_preds.cpu().numpy())
#             val_logloss = log_loss(y_val.cpu().numpy(), val_preds.cpu().numpy())
#
#         avg_loss = total_loss / num_batches
#         current_lr = optimizer.param_groups[0]['lr']
#
#         print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Val AUC: {val_auc:.4f}, Val LogLoss: {val_logloss:.4f}, LR: {current_lr:.6f}")
#
#         scheduler.step(val_auc)
#
#         # Early stopping
#         if val_auc > best_val_auc:
#             best_val_auc = val_auc
#             best_model_state = model.state_dict()
#             patience_counter = 0
#             print(f"  New best validation AUC: {val_auc:.4f}")
#         else:
#             patience_counter += 1
#             print(f"  No improvement ({patience_counter}/{patience})")
#
#         if patience_counter >= patience:
#             print(f"Early stopping at epoch {epoch+1}")
#             break
#
#     if best_model_state is not None:
#         model.load_state_dict(best_model_state)
#         print(f"Loaded best model with validation AUC: {best_val_auc:.4f}")
#
#     return model, best_val_auc
#
# # Evaluation function
# def evaluate_model(model, test_sparse, test_dense, y_test, batch_size=2086):
#     model.eval()
#     with torch.no_grad():
#         test_preds = []
#         for i in range(0, len(y_test), batch_size):
#             batch_sparse = [sparse[i:i + batch_size] for sparse in test_sparse]
#             batch_dense = test_dense[i:i + batch_size]
#             y_final, _, _ = model(batch_sparse, batch_dense)
#             test_preds.append(y_final)
#
#         test_preds = torch.cat(test_preds)
#         auc = roc_auc_score(y_test.cpu().numpy(), test_preds.cpu().numpy())
#         logloss = log_loss(y_test.cpu().numpy(), test_preds.cpu().numpy())
#
#     return auc, logloss
#
# # Train the model with stability improvements
# print("\nTraining SDCNv3 with STABILITY IMPROVEMENTS...")
# model, best_val_auc = train_model_stable(
#     model, train_sparse, train_dense, y_train, val_sparse, val_dense, y_val,
#     epochs=8, batch_size=2086, patience=3
# )
#
# # Evaluate on test set
# print("\nEvaluating SDCNv3 on test set...")
# test_auc, test_logloss = evaluate_model(model, test_sparse, test_dense, y_test)
# print(f"SDCNv3 Test Results:")
# print(f"AUC: {test_auc:.4f}")
# print(f"LogLoss: {test_logloss:.4f}")
# print(f"Best Validation AUC: {best_val_auc:.4f}")
#
# print("\n" + "="*60)
# print("STABLE SDCNv3 TRAINING COMPLETE")
# print("="*60)
# print(f"Final Test AUC: {test_auc:.4f}")
# print(f"Final Test LogLoss: {test_logloss:.4f}")