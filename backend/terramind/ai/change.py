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


def candidate_objects(
    prob: np.ndarray,
    threshold: float,
    a_norm: np.ndarray,
    b_norm: np.ndarray,
    valid: np.ndarray,
    min_pixels: int = 6,
    use_cva: bool = False,
):
    """Candidate change objects for verification.

    Objects of the change model (prob >= threshold), plus - when ``use_cva`` - the connected components of the
    classical CVA+Otsu detector that do not touch any change-model object. CVA candidates let the verifier see
    changes the learned model misses entirely (e.g. a city unlike its training data); they carry a flag so the
    verifier and the analyst know where they came from.

    Returns (labels, n, cva_only[bool, n], cva_rel[H,W]) where cva_rel is the CVA magnitude divided by its Otsu
    threshold (scale-free; > 1 means "changed" for CVA).
    """
    from .metrics import label_objects

    labels, n = objects_from_probability(prob, threshold, valid, min_pixels)
    mag, cmask, thr = cva_detect(a_norm, b_norm, valid)
    cva_rel = (mag / max(float(thr), 1e-6)).astype(np.float32)
    cva_only = np.zeros(n, bool)
    if use_cva:
        clab, cn = label_objects(cmask & valid, min_pixels)
        if cn:
            touching = np.unique(clab[labels > 0])
            keep = np.setdiff1d(np.arange(1, cn + 1), touching)
            remap = np.zeros(cn + 1, np.int32)
            remap[keep] = n + np.arange(1, keep.size + 1)
            add = remap[clab]
            labels = np.where(add > 0, add, labels).astype(labels.dtype)
            cva_only = np.concatenate([cva_only, np.ones(keep.size, bool)])
            n += int(keep.size)
    return labels, n, cva_only, cva_rel
