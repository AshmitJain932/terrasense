"""Single-date surface-water mapping from Sentinel-1 and Sentinel-2, with disagreement-preserving fusion.

Used by the disaster-monitoring workflow (flood extent) and evaluated in Experiment 3
(research/experiments/exp3_cross_sensor.py, Sen1Floods11 hand-labelled chips).

Each sensor gives its own water map and its own validity mask:
  * optical (S2): MNDWI = (green - SWIR1) / (green + SWIR1) > t. Invalid under cloud or shadow and where data
    is missing. Known failure modes: cloud shadow and dark burnt or wet soils read as water; turbid or
    sediment-laden floodwater and flooded vegetation can be missed.
  * SAR (S1, VV gamma0 dB after a 5x5 despeckle): VV < t. Works through cloud. Known failure modes: smooth dry
    surfaces (tarmac, sand, some bare fields) and radar shadow read as water; wind-roughened water and flooded
    vegetation (double bounce) are missed.

Fusion never averages the two into one number. Every pixel gets an explicit state, and only "corroborated"
pixels (both sensors valid and agreeing) are reported as independently corroborated. Pixels where the sensors
disagree are kept as "disputed" rather than resolved silently. Pixels seen by only one sensor are labelled
single-sensor.
"""
from __future__ import annotations

import numpy as np

from .sar import despeckle_db

# Defaults fitted on the Sen1Floods11 hand-labelled *train* split (exp3); see research/exp3_cross_sensor.json.
DEFAULT_T_MNDWI = 0.15
DEFAULT_T_VV_DB = -15.5

STATES = {
    0: "no_data",
    1: "corroborated_dry",
    2: "corroborated_water",
    3: "disputed_optical_water",   # optical says water, SAR says dry
    4: "disputed_sar_water",       # SAR says water, optical says dry
    5: "sar_only_water",           # optical unavailable (cloud / shadow / missing)
    6: "sar_only_dry",
    7: "optical_only_water",       # SAR unavailable
    8: "optical_only_dry",
}


def optical_water(green: np.ndarray, swir1: np.ndarray, t: float = DEFAULT_T_MNDWI) -> tuple[np.ndarray, np.ndarray]:
    """Return (water, finite) from reflectance (0-1) bands. Cloud/shadow masking is applied by the caller."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mndwi = (green - swir1) / (green + swir1)
    finite = np.isfinite(mndwi) & (green > 0) & (swir1 > 0)
    return (mndwi > t) & finite, finite


def sar_water(vv_db: np.ndarray, t: float = DEFAULT_T_VV_DB, despeckle: int = 5) -> tuple[np.ndarray, np.ndarray]:
    vv = despeckle_db(vv_db, despeckle) if despeckle > 1 else vv_db
    finite = np.isfinite(vv)
    return (vv < t) & finite, finite


def fuse_states(opt_water: np.ndarray, opt_valid: np.ndarray, sar_w: np.ndarray, sar_valid: np.ndarray) -> np.ndarray:
    """Per-pixel state codes (see STATES). Pure bookkeeping: no sensor overrides the other."""
    s = np.zeros(opt_water.shape, np.uint8)
    both = opt_valid & sar_valid
    s[both & ~opt_water & ~sar_w] = 1
    s[both & opt_water & sar_w] = 2
    s[both & opt_water & ~sar_w] = 3
    s[both & ~opt_water & sar_w] = 4
    so = sar_valid & ~opt_valid
    s[so & sar_w] = 5
    s[so & ~sar_w] = 6
    oo = opt_valid & ~sar_valid
    s[oo & opt_water] = 7
    s[oo & ~opt_water] = 8
    return s


def summarise_states(states: np.ndarray, pixel_area_m2: float = 100.0) -> dict:
    """Area per state, plus the share of claimed water that is independently corroborated."""
    counts = np.bincount(states.ravel(), minlength=len(STATES))
    out = {STATES[k]: round(float(counts[k]) * pixel_area_m2 / 1e6, 4) for k in STATES}  # km^2
    claimed = counts[2] + counts[5] + counts[7]
    out["water_claimed_km2"] = round(float(claimed) * pixel_area_m2 / 1e6, 4)
    out["water_corroborated_share"] = round(float(counts[2]) / claimed, 4) if claimed else None
    out["disputed_km2"] = round(float(counts[3] + counts[4]) * pixel_area_m2 / 1e6, 4)
    return out
