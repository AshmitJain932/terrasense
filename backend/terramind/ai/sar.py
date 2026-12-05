"""Sentinel-1 SAR change evidence and independence-aware corroboration.

SAR backscatter (gamma0, dB) responds to geometry and dielectric properties, not to reflectance, so it is a
physically independent measurement of the same surface. It is only *diagnostic* for some change types:
  * new structures / built-up  -> backscatter increase (double bounce), typically several dB
  * new open water / flooding  -> strong decrease (specular reflection away from the sensor)
  * water receding             -> increase
  * vegetation phenology       -> NOT diagnostic (moisture/biomass effects of either sign)
Speckle is reduced with a 5x5 boxcar in linear power before the log-ratio.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
from scipy import ndimage

EXPECTED_SIGN = {
    "vegetation_to_built_or_bare": +1,
    "built_or_bare_increase": +1,
    "water_increase": -1,
    "water_decrease": +1,
}


def despeckle_db(db: np.ndarray, size: int = 5) -> np.ndarray:
    lin = np.power(10.0, np.nan_to_num(db, nan=-30.0) / 10.0)
    valid = np.isfinite(db).astype(float)
    num = ndimage.uniform_filter(lin * valid, size)
    den = ndimage.uniform_filter(valid, size)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 10 * np.log10(num / den)
    out[den < 0.5] = np.nan
    return out


def log_ratio_db(before_vv_db: np.ndarray, after_vv_db: np.ndarray) -> np.ndarray:
    return despeckle_db(after_vv_db) - despeckle_db(before_vv_db)


def sar_object_evidence(
    obj_mask: np.ndarray,
    lr_db: np.ndarray,
    category: str,
    s1_before: dict,
    s1_after: dict,
    opt_before: datetime,
    opt_after: datetime,
    aoi: np.ndarray,
    z_thresh: float = 2.0,
) -> dict:
    """Agreement of SAR log-ratio inside the object with the optical change category.

    s1_before/s1_after: {"date": datetime, "relative_orbit": int|None, "orbit_state": str|None, "asset_id": str}
    Returns agreement in {agree, disagree, inconclusive, not_diagnostic, not_comparable} and the reason.
    """
    out = {
        "sensor": "sentinel-1 (gamma0 RTC, VV)",
        "before_date": s1_before["date"].isoformat(),
        "after_date": s1_after["date"].isoformat(),
        "assets": [s1_before.get("asset_id"), s1_after.get("asset_id")],
    }
    if (s1_before.get("relative_orbit") != s1_after.get("relative_orbit")) or (
        s1_before.get("orbit_state") != s1_after.get("orbit_state")
    ):
        return {
            **out,
            "agreement": "not_comparable",
            "reason": "SAR pair has different viewing geometry (relative orbit / pass direction)",
        }
    if not (s1_after["date"] > opt_before and s1_before["date"] < opt_after):
        return {
            **out,
            "agreement": "not_comparable",
            "reason": "SAR interval does not overlap the optical change interval (not independent evidence of this change)",
        }
    vals = lr_db[obj_mask & np.isfinite(lr_db)]
    bg = lr_db[aoi & ~obj_mask & np.isfinite(lr_db)]
    if vals.size < 4 or bg.size < 50:
        return {**out, "agreement": "inconclusive", "reason": "too few valid SAR pixels"}
    med_bg = float(np.median(bg))
    mad = float(np.median(np.abs(bg - med_bg)) * 1.4826) or 0.5
    z = (float(np.mean(vals)) - med_bg) / (mad / np.sqrt(min(vals.size, 25)))
    out.update(
        {
            "mean_log_ratio_db": round(float(np.mean(vals)), 3),
            "background_median_db": round(med_bg, 3),
            "z": round(z, 2),
        }
    )
    exp = EXPECTED_SIGN.get(category)
    if exp is None:
        return {
            **out,
            "agreement": "not_diagnostic",
            "reason": f"SAR backscatter is not diagnostic for '{category}' changes",
        }
    covers = s1_before["date"] <= opt_before and s1_after["date"] >= opt_after
    if np.sign(z) == exp and abs(z) >= z_thresh:
        return {**out, "agreement": "agree", "reason": f"backscatter change of expected sign (z={z:+.1f})"}
    if covers and abs(z) < z_thresh / 2:
        return {
            **out,
            "agreement": "disagree",
            "reason": f"no significant backscatter change (z={z:+.1f}) although the SAR pair brackets the optical interval",
        }
    if np.sign(z) == -exp and abs(z) >= z_thresh:
        return {**out, "agreement": "disagree", "reason": f"backscatter change of the opposite sign (z={z:+.1f})"}
    return {
        **out,
        "agreement": "inconclusive",
        "reason": f"weak SAR signal (z={z:+.1f})"
        + ("" if covers else "; SAR pair does not bracket the optical interval"),
    }
