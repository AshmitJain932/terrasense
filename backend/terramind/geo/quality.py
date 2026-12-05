"""Image-quality assessment: cloud/shadow masks, co-registration, spectral indices, quality indicators.

Every indicator here is a *measurement* of the input data. None of them uses the change model, which keeps
"evidence quality" independent of "model confidence".
"""
from __future__ import annotations

import cv2
import numpy as np

# Sentinel-2 L2A Scene Classification Layer (ESA Sen2Cor) classes
SCL_NODATA, SCL_SATURATED, SCL_DARK, SCL_SHADOW, SCL_VEG, SCL_BARE, SCL_WATER, SCL_UNCLASS = 0, 1, 2, 3, 4, 5, 6, 7
SCL_CLOUD_MED, SCL_CLOUD_HIGH, SCL_CIRRUS, SCL_SNOW = 8, 9, 10, 11


def masks_from_scl(scl: np.ndarray) -> dict[str, np.ndarray]:
    scl = np.nan_to_num(scl, nan=0).astype(np.int16)
    return {"nodata": (scl == SCL_NODATA) | (scl == SCL_SATURATED),
            "cloud": np.isin(scl, [SCL_CLOUD_MED, SCL_CLOUD_HIGH, SCL_CIRRUS]),
            "shadow": scl == SCL_SHADOW,  # SCL "dark area" pixels are deliberately NOT treated as shadow
            "snow": scl == SCL_SNOW,
            "water": scl == SCL_WATER}


def heuristic_cloud_shadow(img: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fallback cloud/shadow test for imagery without a provider mask (e.g. uploads).

    Rules (reflectance 0-1): cloud if blue > 0.18 and visible bands are bright and flat ("whiteness" < 0.7)
    and NDSI < 0.4 (excludes snow); shadow if NIR < 0.12 and SWIR1 < 0.08 and not water-like (MNDWI < 0.2).
    These are coarse rules adapted from Zhu & Woodcock's Fmask first-pass tests; accuracy is substantially
    lower than Sen2Cor/Fmask/OmniCloudMask and the quality report says so (method = "heuristic").
    """
    b, g, r, n, s1 = (img[k] for k in ("B02", "B03", "B04", "B08", "B11"))
    mean_vis = (b + g + r) / 3
    whiteness = (np.abs(b - mean_vis) + np.abs(g - mean_vis) + np.abs(r - mean_vis)) / np.maximum(mean_vis, 1e-6)
    ndsi = (g - s1) / np.maximum(g + s1, 1e-6)
    cloud = (b > 0.18) & (mean_vis > 0.2) & (whiteness < 0.7) & (ndsi < 0.4)
    mndwi = (g - s1) / np.maximum(g + s1, 1e-6)
    shadow = (n < 0.12) & (s1 < 0.08) & (mndwi < 0.2) & ~cloud
    cloud = cv2.dilate(cloud.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return {"cloud": cloud, "shadow": shadow, "nodata": ~np.isfinite(b), "snow": (ndsi > 0.4) & (n > 0.11),
            "water": mndwi > 0.3}


def nd(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a - b) / (a + b)


def spectral_indices(img: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """NDVI (vegetation), NDBI (built-up / bare), MNDWI (open water), BRIGHT (mean visible reflectance)."""
    return {"NDVI": nd(img["B08"], img["B04"]), "NDBI": nd(img["B11"], img["B08"]), "MNDWI": nd(img["B03"], img["B11"]),
            "BRIGHT": (img["B02"] + img["B03"] + img["B04"]) / 3}


def estimate_shift(ref: np.ndarray, mov: np.ndarray, valid: np.ndarray) -> dict:
    """Sub-pixel translation between two single-band images using phase correlation (OpenCV).

    Returns dx, dy (pixels; positive = ``mov`` must move by (dx,dy) to align with ``ref``) and the peak response,
    which is a reliability measure of the estimate (low response = unreliable, e.g. flat or cloudy scenes).
    """
    if valid.mean() < 0.3 or min(ref.shape) < 16:
        return {"dx": 0.0, "dy": 0.0, "response": 0.0, "reliable": False}
    def prep(x):
        x = np.where(valid, x, np.nanmedian(x[valid]))
        x = np.nan_to_num(x).astype(np.float32)
        gx = cv2.Sobel(x, cv2.CV_32F, 1, 0); gy = cv2.Sobel(x, cv2.CV_32F, 0, 1)  # gradients: robust to radiometry
        return np.hypot(gx, gy)
    a, b = prep(ref), prep(mov)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return {"dx": float(-dx), "dy": float(-dy), "response": float(resp), "reliable": bool(resp > 0.05)}


def apply_shift(arr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift (C,H,W) or (H,W) arrays by (dx, dy) pixels with bilinear interpolation; NaN outside."""
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    def one(x):
        return cv2.warpAffine(x.astype(np.float32), M, (x.shape[1], x.shape[0]), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return one(arr) if arr.ndim == 2 else np.stack([one(c) for c in arr])


def quality_summary(masks: dict[str, np.ndarray], aoi: np.ndarray, method: str) -> dict:
    n = max(int(aoi.sum()), 1)
    nod = masks["nodata"] & aoi
    cl = masks["cloud"] & aoi & ~nod
    sh = masks["shadow"] & aoi & ~nod & ~masks["cloud"]
    clear = aoi & ~masks["nodata"] & ~masks["cloud"] & ~masks["shadow"]
    return {"valid_fraction": float(1 - nod.sum() / n), "cloud_fraction": float(cl.sum() / n),
            "shadow_fraction": float(sh.sum() / n), "snow_fraction": float((masks["snow"] & aoi).sum() / n),
            "clear_fraction": float(clear.sum() / n), "mask_method": method}
