                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   # mtm_ops.py
"""
Shared MTM utilities:
- mask_taxa:     random masking for MTM
- mse_loss_masked: MSE computed only on masked positions
- Graph constructors for SGConv:
    * build_knn_graph_from_train
    * load_edge_index_from_csv
    * build_random_graph
"""

from __future__ import annotations
from typing import List, Tuple, Optional
import numpy as np
import torch
import pandas as pd


# ------------------------- MTM core ops ------------------------- #

def mask_taxa(x_np: np.ndarray, mask_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Randomly mask entries in taxa matrix.
    x_np: [N, T] numpy array
    Returns: (masked_x, mask_bool) where mask_bool=True means 'masked'
    """
    if x_np.ndim != 2:
        raise ValueError(f"x_np must be 2D, got {x_np.shape}")
    n, t = x_np.shape
    mask = np.random.rand(n, t) < mask_ratio
    x_masked = x_np.copy()
    x_masked[mask] = 0.0
    return x_masked.astype(np.float32), mask


def mse_loss_masked(pred: torch.Tensor, target: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
    """
    Mean squared error computed ONLY on masked positions.
    pred/target: [B, T]
    mask_bool:   [B, T] (True where masked)
    """
    if pred.shape != target.shape or pred.shape != mask_bool.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape}, target {target.shape}, mask {mask_bool.shape}")
    mask = mask_bool.to(pred.dtype)
    num = torch.sum(mask)
    if num.item() == 0:
        return torch.mean((pred - target) ** 2)
    return torch.sum(((pred - target) ** 2) * mask) / num


# ---------------------- Graph construction ---------------------- #

def build_knn_graph_from_train(
    X_train_np: np.ndarray,
    topk: int = 10,
    use_abs: bool = True,
) -> torch.Tensor:
    """
    Build an undirected kNN graph over taxa using (absolute) Pearson correlation on TRAIN split.
    Args:
        X_train_np: [N, T] matrix (samples x taxa), already normalized externally.
        topk: number of neighbors per node (will be clipped to T-1).
        use_abs: if True, rank by |corr|; else by corr.
    Returns:
        edge_index (torch.long) with shape [2, E], symmetric (both directions).
    """
    if X_train_np.ndim != 2:
        raise ValueError("X_train_np must be 2D [N, T]")
    N, T = X_train_np.shape
    if T < 2:
        raise ValueError("Need at least 2 taxa to build a graph.")
    k = int(min(max(topk, 1), T - 1))

    # Pearson correlation across samples for each taxon pair.
    corr = np.corrcoef(X_train_np, rowvar=False)  # [T, T]
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, -np.inf if use_abs else -1.0)

    edges = set()
    for i in range(T):
        # top-k indices for node i
        scores = np.abs(corr[i]) if use_abs else corr[i]
        nbrs = np.argpartition(-scores, k)[:k]
        for j in nbrs:
            a, b = (i, int(j)) if i <= j else (int(j), i)
            if a != b:
                edges.add((a, b))

    if not edges:
        raise ValueError("kNN graph construction produced 0 edges; try a larger topk.")

    ei = np.array(list(edges), dtype=np.int64)           # [E, 2]
    ei = np.concatenate([ei, ei[:, ::-1]], axis=0)       # symmetrize
    return torch.from_numpy(ei.T).contiguous()           # [2, E]


def load_edge_index_from_csv(edge_csv: str, taxa_cols: List[str]) -> torch.Tensor:
    """
    Read an edge list CSV with at least two columns (src, dst).
    Values may be integer indices or taxa names (matching columns of X).
    Returns edge_index [2, E] (torch.long).
    """
    ed = pd.read_csv(edge_csv)
    if ed.shape[1] < 2:
        raise ValueError("edge_csv must have at least two columns (src, dst).")
    src_raw = ed.iloc[:, 0].to_numpy()
    dst_raw = ed.iloc[:, 1].to_numpy()

    name_to_idx = {name: i for i, name in enumerate(taxa_cols)}

    def to_idx(arr) -> np.ndarray:
        out = []
        for v in arr:
            # allow ints or names
            try:
                out.append(int(v))
            except Exception:
                if v not in name_to_idx:
                    raise ValueError(f"Edge endpoint '{v}' not found among taxa columns.")
                out.append(name_to_idx[v])
        return np.asarray(out, dtype=np.int64)

    src = to_idx(src_raw)
    dst = to_idx(dst_raw)
    if src.shape != dst.shape:
        raise ValueError("src and dst columns have different lengths.")
    ei = np.stack([src, dst], axis=0)
    return torch.from_numpy(ei).long()
