# normalization.py
"""
Normalization utilities for microbiome/multi-taxa data (Python 3).

Provides two TRAIN-SET-FITTED normalizers:
- LogCPMZScoreNormalizer:   log-CPM (library-size normalization) + per-feature z-score
- RobustCLRZScoreNormalizer: robust CLR (zero replacement, per-sample centering) + z-score
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Literal, Optional
import numpy as np

__all__ = [
    "LogCPMZScoreNormalizer",
    "RobustCLRZScoreNormalizer",
]


# ----------------------------- helpers ----------------------------- #

def _check_2d_nonneg(x: np.ndarray, name: str) -> None:
    if not isinstance(x, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2D (got shape {x.shape})")
    if np.any(x < 0):
        raise ValueError(f"{name} contains negative values; expected counts/abundances")


def _zscore_fit(x: np.ndarray, robust: bool, eps: float) -> Dict[str, np.ndarray]:
    if robust:
        med = np.median(x, axis=0)
        mad = np.median(np.abs(x - med), axis=0)
        scale = 1.4826 * mad
        scale = np.clip(scale, eps, None)
        return {"center": med.astype(np.float32), "scale": scale.astype(np.float32)}
    else:
        mean = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        std = np.clip(std, eps, None)
        return {"center": mean.astype(np.float32), "scale": std.astype(np.float32)}


def _zscore_apply(x: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (x - center) / scale


# ----------------------------- LogCPM + z-score ----------------------------- #

@dataclass
class _LogCPMParams:
    feature_mean: Optional[np.ndarray] = None
    feature_std: Optional[np.ndarray] = None
    eps: float = 1e-8
    scale: float = 1e6


class LogCPMZScoreNormalizer:
    """
    Pipeline:
      1) CPM:   x <- scale * x / sum(x, per-sample)
      2) log1p: x <- log1p(x)
      3) z-score per feature using TRAIN-set mean/std (stored and reused)
    """

    def __init__(self, eps: float = 1e-8, scale: float = 1e6):
        self.params = _LogCPMParams(eps=eps, scale=scale)

    def _log_cpm(self, x: np.ndarray) -> np.ndarray:
        denom = x.sum(axis=1, keepdims=True)
        denom = np.clip(denom, self.params.eps, None)
        cpm = self.params.scale * x / denom
        return np.log1p(cpm)

    def fit(self, x_train: np.ndarray) -> "LogCPMZScoreNormalizer":
        _check_2d_nonneg(x_train, "x_train")
        x_lcpm = self._log_cpm(x_train)
        mean = x_lcpm.mean(axis=0)
        std = x_lcpm.std(axis=0, ddof=0)
        std = np.clip(std, self.params.eps, None)
        self.params.feature_mean = mean.astype(np.float32)
        self.params.feature_std = std.astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.params.feature_mean is None or self.params.feature_std is None:
            raise RuntimeError("Call fit() before transform().")
        _check_2d_nonneg(x, "x")
        x_lcpm = self._log_cpm(x)
        return (x_lcpm - self.params.feature_mean) / self.params.feature_std

    def fit_transform(self, x_train: np.ndarray) -> np.ndarray:
        return self.fit(x_train).transform(x_train)

    def get_state(self) -> Dict:
        return {"type": "logcpm", **asdict(self.params)}

    @classmethod
    def from_state(cls, state: Dict) -> "LogCPMZScoreNormalizer":
        obj = cls(eps=state.get("eps", 1e-8), scale=state.get("scale", 1e6))
        obj.params.feature_mean = state["feature_mean"]
        obj.params.feature_std = state["feature_std"]
        return obj


# -------------------------- Robust CLR + z-score ---------------------------- #

@dataclass
class _RobustCLRParams:
    center_mode: Literal["mean", "median"] = "median"
    zscore_mode: Literal["standard", "robust"] = "robust"
    eps: float = 0.5   # pseudocount for counts; adjust for proportions if needed
    z_eps: float = 1e-8
    center_vec: Optional[np.ndarray] = None
    scale_vec: Optional[np.ndarray] = None


class RobustCLRZScoreNormalizer:
    """
    Robust CLR pipeline:
      0) Zero replacement: x <- x + eps
      1) L = log(x + eps)
      2) Per-sample center: subtract mean(L) or median(L) across taxa
      3) Per-feature z-score across samples:
         - 'standard': mean/std
         - 'robust'  : median/(1.4826*MAD)
    """

    def __init__(self,
                 center_mode: Literal["mean", "median"] = "median",
                 zscore_mode: Literal["standard", "robust"] = "robust",
                 eps: float = 0.5,
                 z_eps: float = 1e-8):
        self.params = _RobustCLRParams(center_mode=center_mode, zscore_mode=zscore_mode,
                                       eps=eps, z_eps=z_eps)

    def _clr(self, x: np.ndarray) -> np.ndarray:
        L = np.log(x + self.params.eps)
        if self.params.center_mode == "median":
            c = np.median(L, axis=1, keepdims=True)
        else:
            c = L.mean(axis=1, keepdims=True)
        return L - c

    def fit(self, x_train: np.ndarray) -> "RobustCLRZScoreNormalizer":
        _check_2d_nonneg(x_train, "x_train")
        x_clr = self._clr(x_train)
        stats = _zscore_fit(x_clr, robust=(self.params.zscore_mode == "robust"), eps=self.params.z_eps)
        self.params.center_vec = stats["center"]
        self.params.scale_vec = stats["scale"]
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.params.center_vec is None or self.params.scale_vec is None:
            raise RuntimeError("Call fit() before transform().")
        _check_2d_nonneg(x, "x")
        x_clr = self._clr(x)
        return _zscore_apply(x_clr, self.params.center_vec, self.params.scale_vec)

    def fit_transform(self, x_train: np.ndarray) -> np.ndarray:
        return self.fit(x_train).transform(x_train)

    def get_state(self) -> Dict:
        return {"type": "robust_clr", **asdict(self.params)}

    @classmethod
    def from_state(cls, state: Dict) -> "RobustCLRZScoreNormalizer":
        obj = cls(center_mode=state.get("center_mode", "median"),
                  zscore_mode=state.get("zscore_mode", "robust"),
                  eps=state.get("eps", 0.5),
                  z_eps=state.get("z_eps", 1e-8))
        obj.params.center_vec = state["center_vec"]
        obj.params.scale_vec = state["scale_vec"]
        return obj

