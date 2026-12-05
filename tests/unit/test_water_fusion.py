import numpy as np

from terramind.ai.water import STATES, fuse_states, optical_water, sar_water, summarise_states


def test_fusion_never_claims_corroboration_without_both_sensors():
    rng = np.random.default_rng(0)
    ow, ov, sw, sv = (rng.random((64, 64)) > 0.5 for _ in range(4))
    st = fuse_states(ow & ov, ov, sw & sv, sv)
    corroborated = np.isin(st, [1, 2])
    assert not (corroborated & ~(ov & sv)).any()
    assert ((st == 2) == (ov & sv & ow & sw)).all()
    # disagreement is preserved, not resolved
    assert ((st == 3) == (ov & sv & ow & ~sw)).all()
    assert ((st == 4) == (ov & sv & ~ow & sw)).all()
    assert ((st == 0) == (~ov & ~sv)).all()


def test_summary_counts_and_share():
    st = np.array([[2, 2, 5, 7], [3, 4, 0, 1]], np.uint8)
    s = summarise_states(st, pixel_area_m2=1e6)
    assert s["corroborated_water"] == 2 and s["water_claimed_km2"] == 4
    assert s["water_corroborated_share"] == 0.5 and s["disputed_km2"] == 2
    assert set(STATES.values()) <= set(s)


def test_sensor_rules():
    green = np.array([[0.1, 0.05]])
    swir = np.array([[0.02, 0.2]])
    w, ok = optical_water(green, swir)
    assert w.tolist() == [[True, False]] and ok.all()
    vv = np.full((20, 20), -8.0)
    vv[:, :10] = -22.0
    w, ok = sar_water(vv)
    assert w[:, :5].all() and not w[:, 15:].any()
