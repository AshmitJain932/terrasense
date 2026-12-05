"""Change detectors behind one interface: classical CVA baseline and the deep ensemble."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .metrics import otsu_threshold


def cva_magnitude(a_norm: np.ndarray, b_norm: np.ndarray) -> np.ndarray:
    """Change-vector magnitude over jointly-normalised bands (classical image differencing)."""
    return np.sqrt(((a_norm - b_norm) ** 2).sum(0)).astype(np.float32)


def cva_detect(a_norm: np.ndarray, b_norm: np.ndarray, valid: np.ndarray | None = None, smooth: float = 1.0):
    """Baseline 1: CVA + Otsu threshold (unsupervised). Returns (score, binary mask, threshold)."""
    mag = cva_magnitude(a_norm, b_norm)
    if smooth:
        mag = ndimage.gaussian_filter(mag, smooth)
    v = valid if valid is not None else np.ones(mag.shape, bool)
    thr = otsu_threshold(mag[v])
    return mag, (mag > thr) & v, thr


def objects_from_probability(prob: np.ndarray, threshold: float, valid: np.ndarray, min_pixels: int = 4):
    """Connected components (8-connectivity) of prob >= threshold within valid pixels, size-filtered."""
    from .metrics import label_objects

    return label_objects((prob >= threshold) & valid, min_pixels)
