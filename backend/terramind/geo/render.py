"""PNG renderings for map overlays and reports (true colour, probability heat maps)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def stretch(x: np.ndarray, lo: float = 2, hi: float = 98, valid: np.ndarray | None = None) -> np.ndarray:
    v = x[valid] if valid is not None else x[np.isfinite(x)]
    if v.size == 0:
        return np.zeros_like(x)
    a, b = np.nanpercentile(v, [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-6), 0, 1)


def true_colour_png(r, g, b, valid=None) -> bytes:
    rgb = np.stack([stretch(c, valid=valid) for c in (r, g, b)], -1)
    alpha = (valid if valid is not None else np.isfinite(r)).astype(np.float32)
    rgba = np.concatenate([np.nan_to_num(rgb), alpha[..., None]], -1)
    return _png((rgba * 255).astype(np.uint8))


def sar_png(vv_db: np.ndarray, valid=None) -> bytes:
    g = np.nan_to_num(np.clip((vv_db + 25) / 25, 0, 1))
    alpha = (valid if valid is not None else np.isfinite(vv_db)).astype(np.float32)
    rgba = np.stack([g, g, g, alpha], -1)
    return _png((rgba * 255).astype(np.uint8))


def heat_png(p: np.ndarray, vmin=0.0, vmax=1.0, min_alpha_value=0.15, cmap="magma") -> bytes:
    import matplotlib

    cm = matplotlib.colormaps[cmap]
    z = np.clip((np.nan_to_num(p) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    rgba = cm(z)
    rgba[..., 3] = np.where(z < min_alpha_value, 0, 0.35 + 0.6 * z)
    rgba[~np.isfinite(p), 3] = 0
    return _png((rgba * 255).astype(np.uint8))


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()
