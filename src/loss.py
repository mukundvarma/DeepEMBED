import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# Utilities
# ---------------------------
def _reduce(x, reduction: str):
    if reduction == "none":
        return x
    elif reduction == "mean":
        return x.mean()
    elif reduction == "sum":
        return x.sum()
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

# ---------------------------
# (1) Weighted MSE (downweight zeros)
# ---------------------------
class WeightedMSELoss(nn.Module):
    """
    Weighted MSE where y_true == 0 is downweighted.
    Arguments:
        zero_weight: weight for targets exactly equal to zero (0 < zero_weight <= 1)
        nonzero_weight: weight for non-zero targets (default=1.0)
        reduction: 'mean' | 'sum' | 'none'
    """
    def __init__(self, zero_weight: float = 0.5, nonzero_weight: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.zero_weight = float(zero_weight)
        self.nonzero_weight = float(nonzero_weight)
        self.reduction = reduction

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor):
        se = (y_pred - y_true) ** 2
        w = torch.where(y_true == 0, y_pred.new_tensor(self.zero_weight), y_pred.new_tensor(self.nonzero_weight))
        return _reduce(w * se, self.reduction)

# Optional variant: smoothly scale by |y_true| magnitude.
class MagnitudeWeightedMSELoss(nn.Module):
    """
    Weight increases with |y_true|:
      weight = a + b * |y_true|^gamma
    Use this if you want non-zeros (larger magnitudes) to matter more continuously.
    """
    def __init__(self, a: float = 0.1, b: float = 0.9, gamma: float = 1.0, reduction: str = "mean", eps: float = 1e-8):
        super().__init__()
        self.a = float(a); self.b = float(b); self.gamma = float(gamma)
        self.reduction = reduction; self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor):
        se = (y_pred - y_true) ** 2
        w = self.a + self.b * (y_true.abs() + self.eps).pow(self.gamma)
        return _reduce(w * se, self.reduction)

# ---------------------------
# (2) Balanced MSE (frequency-based reweighting)
# ---------------------------
class BalancedMSELoss(nn.Module):
    """
    Reweights squared errors inversely to the frequency of the target bin.
    Useful for imbalanced regression. Non-differentiable binning is fine (weights depend only on y_true).
    Arguments:
        bin_edges: 1D tensor of bin edges (monotonic). Example: torch.linspace(min, max, B+1)
        reduction: 'mean' | 'sum' | 'none'
        min_count: floor for counts to avoid division by zero
        pow: exponent applied to inverse frequency (1.0 = strict inverse, <1.0 softer)
    """
    def __init__(self, bin_edges: torch.Tensor, reduction: str = "mean", min_count: float = 1.0, pow: float = 1.0):
        super().__init__()
        assert bin_edges.dim() == 1 and bin_edges.numel() >= 2, "Provide bin edges as 1D tensor."
        self.register_buffer("bin_edges", bin_edges)
        self.reduction = reduction
        self.min_count = float(min_count)
        self.pow = float(pow)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor):
        se = (y_pred - y_true) ** 2

        # Assign each y_true to a bin index in [0, B-1]
        # bucketize returns indices in [1..B], shift to [0..B-1]
        idx = torch.bucketize(y_true, self.bin_edges, right=False) - 1
        B = self.bin_edges.numel() - 1
        idx = idx.clamp(min=0, max=B-1)

        # Count per bin
        counts = torch.bincount(idx.view(-1), minlength=B).to(y_true.dtype)
        counts = torch.clamp(counts, min=self.min_count)

        # Inverse-frequency weight per bin
        inv = counts.reciprocal()  # 1 / count
        inv = inv.pow(self.pow)
        # Normalize weights so average weight ~= 1 (optional but nice)
        inv = inv * (counts.numel() / inv.sum()).detach()

        w = inv[idx]
        return _reduce(w * se, self.reduction)