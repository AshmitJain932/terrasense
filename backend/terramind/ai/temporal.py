"""Temporal Earth Memory: seasonal baselines and persistence verification.

* Harmonic baseline (CCDC-style; Zhu & Woodcock 2014): v(t) = c0 + c1*t + sum_k a_k cos(2pi k t) + b_k sin(2pi k t),
  fitted on clear observations before the change window; residual RMSE gives the natural variability.
* Persistence: an apparent change is *persistent* if at least k of the first n valid observations after the
  after-date remain anomalous relative to the pre-change baseline; *transient* if at most n-k remain anomalous
  (it reverted); otherwise undetermined. Fewer than ``min_obs`` later observations -> insufficient_data.
  If the after-date value is itself within the seasonal envelope (|z| < threshold) the test cannot work and the
  status is not_diagnostic (neither corroborating nor contradicting).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np


def decimal_year(d: datetime) -> float:
    start = datetime(d.year, 1, 1, tzinfo=d.tzinfo)
    end = datetime(d.year + 1, 1, 1, tzinfo=d.tzinfo)
    return d.year + (d - start).total_seconds() / (end - start).total_seconds()


def design(t: np.ndarray, harmonics: int = 1, trend: bool = True) -> np.ndarray:
    cols = [np.ones_like(t)]
    if trend:
        cols.append(t - t.mean() if len(t) else t)
    for k in range(1, harmonics + 1):
        cols += [np.cos(2 * np.pi * k * t), np.sin(2 * np.pi * k * t)]
    return np.stack(cols, 1)


@dataclass
class HarmonicFit:
    coef: np.ndarray
    rmse: float
    n: int
    harmonics: int
    t_mean: float
    trend: bool

    def predict(self, t: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(t)]
        if self.trend:
            cols.append(t - self.t_mean)
        for k in range(1, self.harmonics + 1):
            cols += [np.cos(2 * np.pi * k * t), np.sin(2 * np.pi * k * t)]
        return np.stack(cols, 1) @ self.coef


def fit_harmonic(
    t: np.ndarray, v: np.ndarray, harmonics: int = 1, min_obs: int = 6, rmse_floor: float = 0.02
) -> HarmonicFit | None:
    """Robust (one round of 3-sigma outlier rejection) least-squares harmonic fit. None if too few obs."""
    m = np.isfinite(v)
    t, v = t[m], v[m]
    if len(t) < min_obs:
        return None
    span = t.max() - t.min()
    trend = span > 1.5  # don't fit a trend on less than ~1.5 years
    if span < 0.75:
        harmonics = 0  # can't resolve seasonality from less than ~9 months
    X = design(t, harmonics, trend) if trend else design(t, harmonics, False)
    tm = t.mean()
    if trend:
        X[:, 1] = t - tm
    coef, *_ = np.linalg.lstsq(X, v, rcond=None)
    r = v - X @ coef
    s = np.std(r)
    keep = np.abs(r) <= 3 * s + 1e-9
    if keep.sum() >= min_obs and keep.sum() < len(v):
        coef, *_ = np.linalg.lstsq(X[keep], v[keep], rcond=None)
        r = v[keep] - X[keep] @ coef
    dof = max(len(r) - X.shape[1], 1)
    rmse = max(float(np.sqrt((r**2).sum() / dof)), rmse_floor)
    return HarmonicFit(coef, rmse, int(len(t)), harmonics, float(tm), trend)


def persistence(z_after: np.ndarray, thresh: float = 3.0, k: int = 3, n: int = 5, min_obs: int = 3) -> dict:
    """Decide persistent / transient / undetermined / insufficient_data from post-change anomaly scores."""
    z = np.asarray(z_after, float)
    z = z[np.isfinite(z)][:n]
    if len(z) < min_obs:
        return {"status": "insufficient_data", "n_after": int(len(z)), "n_anomalous": int((np.abs(z) >= thresh).sum())}
    an = int((np.abs(z) >= thresh).sum())
    kk = min(k, len(z))
    if an >= kk:
        status = "persistent"
    elif an <= len(z) - kk:
        status = "transient"
    else:
        status = "undetermined"
    return {"status": status, "n_after": int(len(z)), "n_anomalous": an, "k": kk, "threshold_z": thresh}


def object_temporal_evidence(
    series: list[dict], before: datetime, after: datetime, index: str, thresh: float = 3.0, k: int = 3, n: int = 5
) -> dict:
    """Evaluate one object's index time series against its pre-change harmonic baseline.

    ``series`` items: {"date": datetime, "value": float|None, "clear_frac": float, "asset_id": str}.
    Only observations with >= 60 % clear object pixels are used. Observations strictly after ``after`` are
    treated as independent confirmation candidates (the after-image itself is excluded).
    """
    usable = [s for s in series if s["value"] is not None and np.isfinite(s["value"]) and s["clear_frac"] >= 0.6]
    pre = [s for s in usable if s["date"] <= before]
    post = [s for s in usable if s["date"] > after]
    out = {
        "index": index,
        "n_baseline": len(pre),
        "n_post": len(post),
        "status": "insufficient_data",
        "within_seasonal_envelope": None,
        "post_observations": [],
        "method": "harmonic baseline + k-of-n persistence",
    }
    tb = np.array([decimal_year(s["date"]) for s in pre])
    vb = np.array([s["value"] for s in pre])
    fit = fit_harmonic(tb, vb)
    if fit is None:
        out["reason"] = f"need >= 6 clear pre-change observations for a seasonal baseline, have {len(pre)}"
        return out
    after_val = next((s for s in usable if s["date"] == after), None)
    if after_val is not None:
        z_after = (after_val["value"] - fit.predict(np.array([decimal_year(after)]))[0]) / fit.rmse
        out["after_date_z"] = round(float(z_after), 2)
        out["within_seasonal_envelope"] = bool(abs(z_after) < 2.0)
    zs = []
    for s in post[:n]:
        z = (s["value"] - fit.predict(np.array([decimal_year(s["date"])]))[0]) / fit.rmse
        zs.append(z)
        out["post_observations"].append(
            {
                "date": s["date"].isoformat(),
                "value": round(float(s["value"]), 4),
                "z": round(float(z), 2),
                "asset_id": s.get("asset_id"),
            }
        )
    # Direction must match the original change: a large anomaly of opposite sign is not persistence.
    sign = np.sign(out.get("after_date_z", 0.0)) or 1.0
    zs_dir = [z if np.sign(z) == sign else 0.0 for z in zs]
    out.update(persistence(np.array(zs_dir), thresh, k, n))
    out.update({"baseline_rmse": round(fit.rmse, 4), "baseline_n": fit.n, "harmonics": fit.harmonics})
    if out["status"] != "insufficient_data" and "after_date_z" in out and abs(out["after_date_z"]) < thresh:
        # The change at the after-date is itself inside the seasonal envelope, so later observations cannot show
        # whether it persisted: "not anomalous later" would be expected either way. Without this rule, real changes
        # on cropland were labelled "transient" (and hence contradicted) for 90-96 % of injected lasting changes
        # (research/exp2_temporal_persistence.md).
        out["persistence_status_raw"] = out["status"]
        out["status"] = "not_diagnostic"
        out["reason"] = (
            f"the change at the after-date (|z|={abs(out['after_date_z']):.1f}) is within the seasonal variability "
            f"of this location (baseline RMSE {fit.rmse:.3f}); later acquisitions cannot confirm or refute it"
        )
    return out
