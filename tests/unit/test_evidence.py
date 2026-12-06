from datetime import UTC, datetime

import numpy as np
import pytest

from terramind.ai.evidence import (
    ABSTAIN_TEXT,
    PolicyConfig,
    alternative_explanations,
    assess,
    evidence_quality,
    resolution_limit_reason,
    spectral_category,
)

D1 = datetime(2020, 1, 10, tzinfo=UTC)
D2 = datetime(2020, 2, 1, tzinfo=UTC)
D_SUMMER = datetime(2020, 7, 1, tzinfo=UTC)


def masks(shape=(20, 20), cloud=None):
    z = np.zeros(shape, bool)
    m = {"nodata": z.copy(), "cloud": z.copy(), "shadow": z.copy(), "snow": z.copy(), "water": z.copy()}
    if cloud is not None:
        m["cloud"][cloud] = True
    return m


OBJ = np.zeros((20, 20), bool)
OBJ[5:15, 5:15] = True
REG = {"reliable": True, "residual_px": 0.1}
FEAT = {
    "dNDVI": -0.3,
    "dNDBI": 0.15,
    "dMNDWI": -0.02,
    "dBRIGHT": 0.05,
    "abs_dNDVI": 0.3,
    "abs_dNDBI": 0.15,
    "abs_dMNDWI": 0.02,
    "abs_dBRIGHT": 0.05,
    "edge_frac": 0.05,
    "compactness": 0.7,
}


def test_quality_high_when_clear():
    eq = evidence_quality(OBJ, masks(), masks(), REG, 2.0)
    assert eq["level"] == "high" and eq["score"] == pytest.approx(1.0)


def test_quality_drops_with_cloud():
    eq = evidence_quality(OBJ, masks(), masks(cloud=(slice(5, 12), slice(5, 15))), REG, 2.0)
    assert eq["breakdown"]["cloud_after"] == pytest.approx(0.7)
    assert eq["level"] in ("unusable", "low")


def test_category():
    assert spectral_category(FEAT) == "vegetation_to_built_or_bare"
    assert spectral_category({**FEAT, "dMNDWI": 0.4, "dNDVI": -0.2}) == "water_increase"


def test_seasonal_alternative_requires_doy_gap():
    veg = {**FEAT, "dNDBI": 0.01, "abs_dNDBI": 0.01}
    eq = evidence_quality(OBJ, masks(), masks(), REG, 2.0)
    assert not any(
        a["code"] == "seasonal_vegetation" for a in alternative_explanations(veg, eq, D1, D2, PolicyConfig())
    )
    alts = alternative_explanations(veg, eq, D1, D_SUMMER, PolicyConfig())
    assert alts[0]["code"] == "seasonal_vegetation" and alts[0]["strength"] >= 0.7


def test_misregistration_alternative():
    eq = evidence_quality(OBJ, masks(), masks(), {"reliable": False, "residual_px": 0.0}, None)
    alts = alternative_explanations({**FEAT, "edge_frac": 0.8, "compactness": 0.1}, eq, D1, D2, PolicyConfig())
    assert any(a["code"] == "misregistration" for a in alts)


def _assess(conf, eq_level="high", alts=(), temporal=None, sar=None):
    eq = {"score": {"high": 0.95, "medium": 0.7, "low": 0.4, "unusable": 0.1}[eq_level], "level": eq_level}
    return assess(conf, eq, list(alts), temporal, sar, PolicyConfig(tau_supported=0.6, tau_reject=0.2))


def test_policy_abstains_on_low_evidence_even_if_confident():
    st, reasons = _assess(0.99, "low")
    assert st == "insufficient_evidence" and reasons[0] == ABSTAIN_TEXT


def test_policy_uncertain_band_abstains():
    st, reasons = _assess(0.4)
    assert st == "insufficient_evidence" and ABSTAIN_TEXT in reasons


def test_policy_supported_and_corroborated():
    assert _assess(0.8)[0] == "supported"
    assert _assess(0.8, temporal={"status": "persistent"})[0] == "corroborated"
    assert _assess(0.8, sar={"agreement": "agree"})[0] == "corroborated"


def test_policy_contradictions():
    assert _assess(0.95, temporal={"status": "transient"})[0] == "contradicted"
    assert _assess(0.8, sar={"agreement": "disagree"})[0] == "contradicted"


def test_policy_alternative_explanation():
    st, _ = _assess(0.8, alts=[{"code": "cloud_or_shadow", "strength": 0.9, "evidence": "x"}])
    assert st == "likely_false_positive"
    # a very confident model is not overridden by a moderate alternative
    assert _assess(0.95, alts=[{"code": "cloud_or_shadow", "strength": 0.9, "evidence": "x"}])[0] == "supported"


def test_not_diagnostic_sar_does_not_corroborate():
    assert _assess(0.8, sar={"agreement": "not_diagnostic"})[0] == "supported"


def test_abstention_names_the_limiting_factors():
    from terramind.ai.evidence import quality_limiting_factors

    b = {
        "clear_in_both_dates": 1.0,
        "registration_reliable": False,
        "registration_factor": 0.7,
        "registration_residual_px": 0.8,
        "illumination_factor": 0.85,
        "sun_elevation_difference_deg": 16.1,
        "mask_method_factor": 1.0,
        "snow_fraction": 0.0,
    }
    out = quality_limiting_factors(b)
    assert len(out) == 2
    assert "co-registration" in out[0] and "sun elevation differs by 16 deg" in out[1]
    assert quality_limiting_factors({"clear_in_both_dates": 1.0, "registration_factor": 1.0}) == []


def _cloudy_object(heuristic: bool):
    """An object 25% covered by mask-flagged cloud in the after image, with a provider or heuristic mask."""
    ma = masks(cloud=(slice(5, 15), slice(5, 7)))
    mb = masks()
    if heuristic:
        ma["_method"] = mb["_method"] = "heuristic"
    reg = {"reliable": True, "residual_px": 0.1}
    eq = evidence_quality(OBJ, mb, ma, reg, 2.0)
    eq = {**eq, "level": "high"}  # isolate the alternative-explanation rule from the evidence-quality rule
    return eq, alternative_explanations(FEAT, eq, D1, D2, PolicyConfig())


def test_provider_cloud_mask_can_reject():
    eq, alts = _cloudy_object(heuristic=False)
    cloud = next(a for a in alts if a["code"] == "cloud_or_shadow")
    assert cloud["can_reject"] and cloud["strength"] >= PolicyConfig().alt_explanation_strength
    assert assess(0.8, eq, alts, None, None, PolicyConfig())[0] == "likely_false_positive"


def test_heuristic_cloud_mask_cannot_reject_on_its_own():
    eq, alts = _cloudy_object(heuristic=True)
    cloud = next(a for a in alts if a["code"] == "cloud_or_shadow")
    assert not cloud["can_reject"] and "heuristic mask" in cloud["evidence"]
    assert assess(0.8, eq, alts, None, None, PolicyConfig())[0] == "supported"


def test_resolution_limit_reason():
    assert resolution_limit_reason(19, 10.0).startswith("small object (19 pixels, 0.19 ha at 10 m)")
    assert resolution_limit_reason(20, 10.0) is None
