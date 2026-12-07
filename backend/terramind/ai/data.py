"""Band conventions, normalisation and dataset utilities shared by training and inference."""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

import numpy as np

# Canonical Sentinel-2 band set used by the optical change models (10 m + 20 m bands; no 60 m atmospheric bands).
S2_MODEL_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
# OSCD stores all 13 bands in this order (verified from per-band medians: B09/B10 are water-vapour/cirrus levels).
OSCD_BAND_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
OSCD_INDEX = [OSCD_BAND_ORDER.index(b) for b in S2_MODEL_BANDS]


def normalise_pair(
    a: np.ndarray,
    b: np.ndarray,
    valid: np.ndarray | None = None,
    eps: float = 1e-6,
    stats_mask: np.ndarray | None = None,
):
    """Jointly standardise a co-registered image pair band-by-band.

    Statistics (median, IQR) are computed over pixels of both dates in ``stats_mask`` (default: ``valid``) so
    that relative differences between dates are preserved while absolute radiometric scale (L1C vs L2A, sensor
    gain) is removed. Only pixels outside ``valid`` are filled with 0 (the band median after standardisation):
    pixels excluded from the statistics (e.g. flagged cloud) keep their values so a change there stays visible
    to the model and is judged later by the evidence engine rather than silently erased.
    """
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    if valid is None:
        valid = np.isfinite(a).all(0) & np.isfinite(b).all(0)
    out_a = np.zeros_like(a)
    out_b = np.zeros_like(b)
    sm = valid if stats_mask is None else (stats_mask & valid)
    for i in range(a.shape[0]):
        vals = np.concatenate([a[i][sm], b[i][sm]])
        if vals.size < 16:
            continue
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        scale = max(q75 - q25, eps)
        out_a[i] = np.clip((a[i] - med) / scale, -10, 10)
        out_b[i] = np.clip((b[i] - med) / scale, -10, 10)
    out_a[:, ~valid] = 0
    out_b[:, ~valid] = 0
    return out_a, out_b


@dataclass
class ChangePair:
    name: str
    image1: np.ndarray  # (C,H,W) raw reflectance-like values in S2_MODEL_BANDS order
    image2: np.ndarray
    mask: np.ndarray  # (H,W) uint8 {0,1}


def load_oscd(root: str | pathlib.Path, split: str) -> list[ChangePair]:
    root = pathlib.Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    pairs = []
    for m in manifest:
        if m["split"] != split:
            continue
        z = np.load(root / m["file"])
        pairs.append(
            ChangePair(
                m["file"].replace(".npz", ""),
                z["image1"][OSCD_INDEX],
                z["image2"][OSCD_INDEX],
                z["mask"].astype(np.uint8),
            )
        )
    return pairs


# Fixed, documented city-level split of the 14 OSCD training cities into train/validation.
# Validation cities are used ONLY for early stopping, temperature scaling, verifier fitting and threshold
# selection. The 10 official test cities are never touched before final evaluation.
OSCD_VAL_CITIES = ["train_02", "train_07", "train_11"]


def split_train_val(pairs: list[ChangePair]):
    tr = [p for p in pairs if p.name not in OSCD_VAL_CITIES]
    va = [p for p in pairs if p.name in OSCD_VAL_CITIES]
    return tr, va


def sample_patches(
    pairs, n: int, size: int, rng: np.random.Generator, pos_frac: float = 0.5, normed=None, weights=None
):
    """Random crops with flips/rot90 and date swap. Half the crops are centred on change pixels.

    Pairs are drawn in proportion to their area unless ``weights`` (one per pair) is given."""
    A, B, M = [], [], []
    norm = normed if normed is not None else [normalise_pair(p.image1, p.image2) for p in pairs]
    weights = np.array([p.mask.size for p in pairs] if weights is None else weights, dtype=float)
    weights /= weights.sum()
    for _ in range(n):
        k = rng.choice(len(pairs), p=weights)
        a, b = norm[k]
        m = pairs[k].mask
        H, W = m.shape
        s = min(size, H, W)
        if rng.random() < pos_frac and m.any():
            ys, xs = np.nonzero(m)
            j = rng.integers(len(ys))
            y0 = int(np.clip(ys[j] - s // 2 + rng.integers(-s // 4, s // 4 + 1), 0, H - s))
            x0 = int(np.clip(xs[j] - s // 2 + rng.integers(-s // 4, s // 4 + 1), 0, W - s))
        else:
            y0, x0 = int(rng.integers(0, H - s + 1)), int(rng.integers(0, W - s + 1))
        pa, pb, pm = a[:, y0 : y0 + s, x0 : x0 + s], b[:, y0 : y0 + s, x0 : x0 + s], m[y0 : y0 + s, x0 : x0 + s]
        r = int(rng.integers(4))
        pa, pb, pm = np.rot90(pa, r, (1, 2)), np.rot90(pb, r, (1, 2)), np.rot90(pm, r)
        if rng.random() < 0.5:
            pa, pb, pm = pa[:, :, ::-1], pb[:, :, ::-1], pm[:, ::-1]
        if rng.random() < 0.5:
            pa, pb = pb, pa
        A.append(np.ascontiguousarray(pa))
        B.append(np.ascontiguousarray(pb))
        M.append(np.ascontiguousarray(pm))
    return np.stack(A), np.stack(B), np.stack(M)[:, None].astype(np.float32)
