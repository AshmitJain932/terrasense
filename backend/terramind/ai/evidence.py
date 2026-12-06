"""Evidence quality, alternative explanations, spectral categorisation and the system-assessment policy.

Design rule: three separate axes.
  1. model_confidence   - calibrated object verifier probability (learned)
  2. evidence_quality   - measured data quality of the pixels behind the object (NOT learned, NOT model-based)
  3. system_assessment  - policy decision combining 1, 2, temporal and cross-sensor evidence + reasons
They are stored separately and are never multiplied into a single "trust score".
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

ABSTAIN_TEXT = "Insufficient evidence for a reliable conclusion."
# Objects smaller than this (in analysis-grid pixels; 0.2 ha at 10 m) are near the sensor's resolution limit.
RESOLUTION_LIMIT_PX = 20


@dataclass
class PolicyConfig:
    # thresholds on the calibrated object probability (selected on validation cities; see research/benchmark_report.md)
    tau_supported: float = 0.6
    tau_reject: float = 0.2
    min_evidence_for_conclusion: str = "medium"  # objects with lower evidence quality -> abstain
    alt_explanation_strength: float = 0.7  # alternative explanation this strong -> likely false positive
    cloud_contamination: float = 0.2  # fraction of object pixels cloud/shadow in either date
    seasonal_doy_gap_days: int = 45

    def to_json(self):
        return dict(self.__dict__)


LEVELS = ["unusable", "low", "medium", "high"]


def doy_gap(a: datetime, b: datetime) -> int:
    d = abs(a.timetuple().tm_yday - b.timetuple().tm_yday)
    return min(d, 365 - d)


def evidence_quality(
    obj_mask: np.ndarray, qa_before: dict, qa_after: dict, registration: dict, sun_elev_diff: float | None
) -> dict:
    """Measured quality of the evidence for one object (0..1) with a full breakdown."""
    n = max(int(obj_mask.sum()), 1)

    def frac(m):
        return float((m & obj_mask).sum() / n)

    nod = frac(qa_before["nodata"] | qa_after["nodata"])
    cloud_b, cloud_a = frac(qa_before["cloud"]), frac(qa_after["cloud"])
    shadow_b, shadow_a = frac(qa_before["shadow"]), frac(qa_after["shadow"])
    snow = frac(qa_before["snow"] | qa_after["snow"])
    clear_both = frac(
        ~(
            qa_before["nodata"]
            | qa_after["nodata"]
            | qa_before["cloud"]
            | qa_after["cloud"]
            | qa_before["shadow"]
            | qa_after["shadow"]
        )
    )
    reg_ok = registration.get("reliable", False)
    resid = float(registration.get("residual_px", 0.0))
    reg_factor = 1.0 if (reg_ok and resid <= 0.3) else (0.85 if reg_ok and resid <= 0.6 else 0.7)
    illum_factor = 1.0 if sun_elev_diff is None or sun_elev_diff < 15 else 0.85
    mask_factor = 1.0 if qa_before.get("_method") != "heuristic" and qa_after.get("_method") != "heuristic" else 0.8
    score = clear_both * reg_factor * illum_factor * mask_factor * (1 - 0.5 * snow)
    level = "high" if score >= 0.85 else "medium" if score >= 0.6 else "low" if score >= 0.3 else "unusable"
    return {
        "score": round(score, 4),
        "level": level,
        "breakdown": {
            "clear_in_both_dates": round(clear_both, 4),
            "nodata_fraction": round(nod, 4),
            "cloud_before": round(cloud_b, 4),
            "cloud_after": round(cloud_a, 4),
            "shadow_before": round(shadow_b, 4),
            "shadow_after": round(shadow_a, 4),
            "snow_fraction": round(snow, 4),
            "registration_reliable": reg_ok,
            "registration_residual_px": round(resid, 3),
            "registration_factor": reg_factor,
            "sun_elevation_difference_deg": None if sun_elev_diff is None else round(sun_elev_diff, 2),
            "illumination_factor": illum_factor,
            "mask_method_factor": mask_factor,
            "mask_heuristic": mask_factor < 1.0,
        },
    }


def spectral_category(f: dict) -> str:
    """Spectral character of the change from index deltas. Describes reflectance behaviour, not land use intent."""
    dv, db, dw = f["dNDVI"], f["dNDBI"], f["dMNDWI"]
    if dw > 0.2 and dv < 0:
        return "water_increase"
    if dw < -0.2:
        return "water_decrease"
    if dv < -0.1 and db > 0.03:
        return "vegetation_to_built_or_bare"
    if dv < -0.1:
        return "vegetation_loss"
    if dv > 0.1:
        return "vegetation_gain"
    if db > 0.05:
        return "built_or_bare_increase"
    return "surface_change"


def alternative_explanations(
    f: dict,
    eq: dict,
    before: datetime,
    after: datetime,
    cfg: PolicyConfig,
    temporal: dict | None = None,
    platforms: tuple | None = None,
) -> list[dict]:
    """Competing non-change explanations, each with the measured trigger and a 0..1 strength."""
    alts = []
    b = eq["breakdown"]
    cont = max(b["cloud_before"] + b["shadow_before"], b["cloud_after"] + b["shadow_after"])
    if cont >= 0.05:
        # A heuristic mask also flags bright new surfaces (concrete, bare soil) as cloud, so on its own it may lower
        # confidence (via evidence quality) but not reject a change. Provider masks (e.g. Sentinel-2 SCL) can.
        heuristic = bool(b.get("mask_heuristic", b.get("mask_method_factor", 1.0) < 1.0))
        alts.append(
            {
                "code": "cloud_or_shadow",
                "strength": round(min(1.0, cont / max(cfg.cloud_contamination, 1e-6) * 0.7), 3),
                "evidence": f"{cont:.0%} of object pixels are cloud/shadow-masked in at least one date"
                + (" (heuristic mask; bright new surfaces can be mis-flagged as cloud)" if heuristic else ""),
                "can_reject": not heuristic,
            }
        )
    if f["edge_frac"] > 0.35 and (
        f["compactness"] < 0.3 or not b["registration_reliable"] or b["registration_residual_px"] > 0.3
    ):
        alts.append(
            {
                "code": "misregistration",
                "strength": round(min(1.0, f["edge_frac"] * 1.3), 3),
                "evidence": f"{f['edge_frac']:.0%} of object pixels lie on strong edges in both images; "
                f"compactness {f['compactness']:.2f}; residual shift {b['registration_residual_px']:.2f} px",
            }
        )
    gap = doy_gap(before, after)
    veg_dominated = f["abs_dNDVI"] > 0.1 and f["abs_dNDBI"] < 0.6 * f["abs_dNDVI"] and f["abs_dMNDWI"] < f["abs_dNDVI"]
    if veg_dominated and gap >= cfg.seasonal_doy_gap_days:
        s = 0.5 + 0.5 * min(gap / 120, 1.0)
        if temporal and temporal.get("within_seasonal_envelope") is True:
            s = max(s, 0.85)
        alts.append(
            {
                "code": "seasonal_vegetation",
                "strength": round(s, 3),
                "evidence": f"change dominated by NDVI ({f['dNDVI']:+.2f}) with {gap} days of seasonal (day-of-year) gap",
            }
        )
    elif temporal and temporal.get("within_seasonal_envelope") is True:
        alts.append(
            {
                "code": "seasonal_variation",
                "strength": 0.8,
                "evidence": "after-date value lies within the historical seasonal envelope for this object",
            }
        )
    if f["abs_dMNDWI"] > 0.2 and abs(f["dNDBI"]) < 0.1:
        alts.append(
            {
                "code": "water_level_fluctuation",
                "strength": 0.5,
                "evidence": f"water index change {f['dMNDWI']:+.2f}; may be tidal/seasonal water level",
            }
        )
    if (
        b["sun_elevation_difference_deg"] is not None
        and b["sun_elevation_difference_deg"] >= 15
        and f["abs_dBRIGHT"] > 2 * max(f["abs_dNDVI"], f["abs_dNDBI"], 1e-3) * 0.05
    ):
        alts.append(
            {
                "code": "illumination_difference",
                "strength": 0.4,
                "evidence": f"sun elevation differs by {b['sun_elevation_difference_deg']:.0f} deg",
            }
        )
    if b["snow_fraction"] > 0.2:
        alts.append(
            {
                "code": "snow",
                "strength": round(min(1.0, b["snow_fraction"] * 1.5), 3),
                "evidence": f"{b['snow_fraction']:.0%} of object pixels snow-flagged",
            }
        )
    if platforms and len(set(platforms)) > 1:
        alts.append(
            {
                "code": "sensor_difference",
                "strength": 0.1,
                "evidence": f"different platforms ({', '.join(sorted(set(platforms)))}); radiometry harmonised",
            }
        )
    return sorted(alts, key=lambda x: -x["strength"])


def resolution_limit_reason(area_px: int, res_m: float) -> str | None:
    """A caution for objects near the resolution limit (it informs the analyst; it does not change the decision)."""
    if area_px >= RESOLUTION_LIMIT_PX:
        return None
    return (
        f"small object ({area_px} pixels, {area_px * res_m**2 / 10_000:.2f} ha at {res_m:g} m): near the resolution "
        "limit, where detections are less reliable"
    )


def quality_limiting_factors(b: dict) -> list[str]:
    """Plain-language list of what lowered the evidence-quality score (the factors in evidence_quality())."""
    out = []
    clear = b.get("clear_in_both_dates")
    if clear is not None and clear < 0.95:
        out.append(f"only {clear:.0%} of the object is clear in both dates (cloud, shadow or missing data)")
    if b.get("registration_factor", 1.0) < 1.0:
        if not b.get("registration_reliable", True):
            out.append(
                "co-registration of the two dates could not be estimated reliably (weak phase-correlation peak), "
                "so sub-pixel alignment is not assured"
            )
        else:
            out.append(f"residual misalignment of {b.get('registration_residual_px', 0):.2f} px between the dates")
    if b.get("illumination_factor", 1.0) < 1.0:
        out.append(f"sun elevation differs by {b.get('sun_elevation_difference_deg') or 0:.0f} deg between the dates")
    if b.get("mask_method_factor", 1.0) < 1.0:
        out.append("cloud mask is heuristic (no provider mask), so thin cloud may be missed")
    if (b.get("snow_fraction") or 0) > 0:
        out.append(f"{b['snow_fraction']:.0%} of the object is snow-covered")
    return out


def assess(
    model_conf: float, eq: dict, alts: list[dict], temporal: dict | None, sar: dict | None, cfg: PolicyConfig
) -> tuple[str, list[str]]:
    """Return (system_assessment, reasons). Never alters model_conf or evidence quality."""
    reasons: list[str] = []
    if LEVELS.index(eq["level"]) < LEVELS.index(cfg.min_evidence_for_conclusion):
        reasons += [ABSTAIN_TEXT, f"evidence quality is {eq['level']} ({eq['score']:.2f})"]
        reasons += quality_limiting_factors(eq.get("breakdown") or {})
        return "insufficient_evidence", reasons
    strong = [
        a
        for a in alts
        if a["strength"] >= cfg.alt_explanation_strength
        and a["code"] != "sensor_difference"
        and a.get("can_reject", True)
    ]
    t_status = (temporal or {}).get("status")
    if t_status == "transient":
        reasons.append("later observations show the area returned to its pre-change state (transient)")
        return "contradicted", reasons
    if strong and model_conf < 0.9:
        reasons.append(f"alternative explanation dominates: {strong[0]['code']} ({strong[0]['evidence']})")
        return "likely_false_positive", reasons
    if model_conf < cfg.tau_reject:
        reasons.append(f"calibrated probability {model_conf:.2f} below rejection threshold {cfg.tau_reject:.2f}")
        return "likely_false_positive", reasons
    if model_conf < cfg.tau_supported:
        reasons += [
            ABSTAIN_TEXT,
            f"calibrated probability {model_conf:.2f} in the uncertain band "
            f"[{cfg.tau_reject:.2f}, {cfg.tau_supported:.2f})",
        ]
        return "insufficient_evidence", reasons
    sar_agree = (sar or {}).get("agreement")
    if sar_agree == "disagree":
        reasons.append("independent SAR observation shows no consistent backscatter change over a covering interval")
        return "contradicted", reasons
    corroborations = []
    if t_status == "persistent":
        corroborations.append("change persists in later independent acquisitions")
    if sar_agree == "agree":
        corroborations.append("independent SAR backscatter change is consistent")
    reasons.append(
        f"calibrated probability {model_conf:.2f} >= {cfg.tau_supported:.2f} with {eq['level']} evidence quality"
    )
    if corroborations:
        return "corroborated", reasons + corroborations
    return "supported", reasons
