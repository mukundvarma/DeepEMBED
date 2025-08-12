# finetune.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import models
from models.mlp import MLP_MTM, MLPWithMetadata_MTM
from models.resnet import ResNet_MTM, ResNetWithMetadata_MTM
from models.sgc import SGConv_MTM, SGConvWithMetadata_MTM
from mtm_ops import mask_taxa, mse_loss_masked
from mtm_ops import build_knn_graph_from_train

# --------------------
# Config
# --------------------
CHECKPOINT = "checkpoints/mlp_mtm.pt"  # point to the saved MTM checkpoint
NUM_CLASSES = 2
EPOCHS = 30
BATCH_SIZE = 64
LR = 1e-3
SEED = 42

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)


def build_random_graph(n_taxa: int, num_edges: int = 1000, device="cpu"):
    src = np.random.randint(0, n_taxa, size=(num_edges,))
    dst = np.random.randint(0, n_taxa, size=(num_edges,))
    edge_index = np.stack([src, dst], axis=0)
    return torch.from_numpy(edge_index).long().to(device)


def iterate_minibatches(X_matrix, y, X_metadata_matrix=None, batch_size=32, shuffle=True):
    indices = np.arange(X_matrix.shape[0])
    if shuffle:
        np.random.shuffle(indices)
    for i in range(0, len(indices), batch_size):
        selected_indices = indices[i:i + batch_size]
        if X_metadata_matrix is None:
            yield X_matrix[selected_indices], y[selected_indices]
        else:
            yield X_matrix[selected_indices], X_metadata_matrix[selected_indices], y[selected_indices]


def main():
    # --------------------
    # Load checkpoint and rebuild model
    # --------------------
    ckpt = torch.load(CHECKPOINT, map_location=device)
    model_type = ckpt["model_type"]
    use_meta = ckpt["use_metadata"]
    n_taxa = ckpt["n_taxa"]
    meta_dim = ckpt.get("meta_dim", 0)

    if model_type == "mlp" and not use_meta:
        base = MLP_MTM(input_dim=n_taxa, hidden_dim=ckpt.get("hidden_dim", 256))
    elif model_type == "mlp" and use_meta:
        base = MLPWithMetadata_MTM(input_dim_taxa=n_taxa, input_dim_meta=meta_dim, hidden_dim=ckpt.get("hidden_dim", 256))
    elif model_type == "resnet" and not use_meta:
        base = ResNet_MTM(input_dim=n_taxa, hidden_dim=ckpt.get("hidden_dim", 256), n_blocks=3, dropout=0.1)
    elif model_type == "resnet" and use_meta:
        base = ResNetWithMetadata_MTM(input_dim_taxa=n_taxa, input_dim_meta=meta_dim,
                                      hidden_dim=ckpt.get("hidden_dim", 256), n_blocks_taxa=3, n_blocks_meta=2, dropout=0.1)
    elif model_type == "sgc" and not use_meta:
        base = SGConv_MTM(n_taxa=n_taxa, hidden_dim=64, k_hops=2, dropout=0.1)
    elif model_type == "sgc" and use_meta:
        base = SGConvWithMetadata_MTM(n_taxa=n_taxa, meta_dim=meta_dim, hidden_dim=64, meta_hidden=64, k_hops=2, dropout=0.1)
    else:
        raise ValueError("Unsupported checkpoint model configuration")

    base.load_state_dict(ckpt["state_dict"])
    base.to(device)
    base.eval()  # we fine-tune end-to-end below, but start in eval for feature extraction shape checks

    # Classifier head on top of embeddings
    embed_dim = base.embed_dim
    clf_head = nn.Linear(embed_dim, NUM_CLASSES).to(device)

    # Optionally choose to fine-tune end-to-end:
    finetune_params = list(base.parameters()) + list(clf_head.parameters())
    optimizer = optim.Adam(finetune_params, lr=LR)
    criterion = nn.CrossEntropyLoss()

    # --------------------
    # Synthetic labeled data (replace with real labels)
    # --------------------
    n_samples = 1500
    X = np.random.randn(n_samples, n_taxa).astype(np.float32)
    scaler_taxa = StandardScaler()
    X = scaler_taxa.fit_transform(X).astype(np.float32)

    if use_meta:
        X_meta = np.random.randn(n_samples, meta_dim).astype(np.float32)
        scaler_meta = StandardScaler()
        X_meta = scaler_meta.fit_transform(X_meta).astype(np.float32)
    else:
        X_meta = None

    y = np.random.randint(0, NUM_CLASSES, size=(n_samples,)).astype(np.int64)

    X_train, X_val = train_test_split(np.arange(n_samples), test_size=0.2, random_state=SEED)
    X_tr, X_vl = X[X_train], X[X_val]
    y_tr, y_vl = y[X_train], y[X_val]
    Xm_tr = X_meta[X_train] if use_meta else None
    Xm_vl = X_meta[X_val] if use_meta else None

    # Load taxa data
    taxa_dataframe = pd.read_csv(TAXA_CSV)
    X_taxa_matrix = taxa_dataframe.values.astype(np.float32)
    number_of_samples, number_of_taxa = X_taxa_matrix.shape

    # Optional metadata
    if USE_METADATA:
        metadata_dataframe = pd.read_csv(METADATA_CSV)
        X_metadata_matrix = metadata_dataframe.values.astype(np.float32)
        metadata_dimension = X_metadata_matrix.shape[1]
    else:
        X_metadata_matrix = None
        metadata_dimension = 8  # fallback for model construction

    # Scale taxa + metadata
    scaler_taxa = StandardScaler()
    X_taxa_matrix = scaler_taxa.fit_transform(X_taxa_matrix).astype(np.float32)
    if USE_METADATA:
        scaler_metadata = StandardScaler()
        X_metadata_matrix = scaler_metadata.fit_transform(X_metadata_matrix).astype(np.float32)

    train_indices, val_indices = train_test_split(np.arange(number_of_samples), test_size=0.2, random_state=SEED)
    X_taxa_train_matrix = X_taxa_matrix[train_indices]
    X_taxa_val_matrix = X_taxa_matrix[val_indices]
    X_metadata_train_matrix = X_metadata_matrix[train_indices] if USE_METADATA else None
    X_metadata_val_matrix = X_metadata_matrix[val_indices] if USE_METADATA else None

    # Graph for SGConv
    if MODEL_TYPE == "sgc":
        edge_index = build_knn_graph_from_train(X_taxa_train_matrix, topk=10, use_abs=True).to(device)
    else:
        edge_index = None

    # --------------------
    # Fine-tuning
    # --------------------
    for epoch in range(1, EPOCHS + 1):
        base.train()
        clf_head.train()
        losses = []
        if use_meta:
            for xb, mb, yb in iterate_minibatches(X_tr, y_tr, Xm_tr, batch_size=BATCH_SIZE, shuffle=True):
                xb_t = torch.from_numpy(xb).to(device)
                mb_t = torch.from_numpy(mb).to(device)
                yb_t = torch.from_numpy(yb).long().to(device)

                optimizer.zero_grad()
                # Get embeddings
                if model_type == "sgc":
                    z = base.encode(xb_t, edge_index, mb_t)
                else:
                    z = base.encode(xb_t, mb_t)
                logits = clf_head(z)
                loss = criterion(logits, yb_t)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
        else:
            for xb, yb in iterate_minibatches(X_tr, y_tr, None, batch_size=BATCH_SIZE, shuffle=True):
                xb_t = torch.from_numpy(xb).to(device)
                yb_t = torch.from_numpy(yb).long().to(device)

                optimizer.zero_grad()
                if model_type == "sgc":
                    z = base.encode(xb_t, edge_index)
                else:
                    z = base.encode(xb_t)
                logits = clf_head(z)
                loss = criterion(logits, yb_t)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())

        # Validation
        base.eval()
        clf_head.eval()
        with torch.no_grad():
            x_vt = torch.from_numpy(X_vl).to(device)
            if use_meta:
                m_vt = torch.from_numpy(Xm_vl).to(device)
                if model_type == "sgc":
                    z_v = base.encode(x_vt, edge_index, m_vt)
                else:
                    z_v = base.encode(x_vt, m_vt)
            else:
                if model_type == "sgc":
                    z_v = base.encode(x_vt, edge_index)
                else:
                    z_v = base.encode(x_vt)
            logits_v = clf_head(z_v)
            pred_v = logits_v.argmax(dim=1).cpu().numpy()
            acc = (pred_v == y_vl).mean()

        print(f"Epoch {epoch:03d} | train_loss={np.mean(losses):.4f} | val_acc={acc:.4f}")

    print("Done.")


if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)
    main()
