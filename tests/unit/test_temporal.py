from datetime import UTC, datetime, timedelta

import numpy as np

from terramind.ai.temporal import decimal_year, fit_harmonic, object_temporal_evidence, persistence


def test_harmonic_fit_recovers_seasonality():
    t = np.linspace(2019, 2022, 80)
    v = 0.5 + 0.2 * np.cos(2 * np.pi * t) + 0.1 * np.sin(2 * np.pi * t)
    fit = fit_harmonic(t, v + np.random.default_rng(0).normal(0, 0.01, t.size))
    assert fit is not None and fit.harmonics == 1
    pred = fit.predict(t)
    assert np.abs(pred - v).max() < 0.02
    assert fit.rmse < 0.03


def test_fit_requires_minimum_observations():
    assert fit_harmonic(np.array([2020.1, 2020.2]), np.array([0.1, 0.2])) is None


def test_persistence_statuses():
    assert persistence(np.array([4, 5, 6, 4, 5]))["status"] == "persistent"
    assert persistence(np.array([0.1, 0.5, -0.3, 0.2, 0.0]))["status"] == "transient"
    assert persistence(np.array([4, 0.1, 5, 0.2, 0.1]))["status"] == "transient"
    assert persistence(np.array([4.0, 5.0]))["status"] == "insufficient_data"
    assert persistence(np.array([4, 4, 0.1, 0.1, 5]))["status"] == "persistent"
    assert persistence(np.array([4, 0.1, 5, 0.2]))["status"] == "undetermined"


def _series(level_after, revert=False, n_pre=30, n_post=6, missing=False):
    start = datetime(2019, 1, 5, tzinfo=UTC)
    out = []
    for i in range(n_pre + n_post + 1):
        d = start + timedelta(days=12 * i)
        seasonal = 0.4 + 0.15 * np.cos(2 * np.pi * decimal_year(d))
        val = seasonal
        if i >= n_pre:
            val = seasonal + level_after if not (revert and i > n_pre) else seasonal
        out.append(
            {"date": d, "value": float(val), "clear_frac": 0.0 if (missing and i > n_pre) else 1.0, "asset_id": str(i)}
        )
    return out, out[n_pre - 1]["date"], out[n_pre]["date"]


def test_object_temporal_persistent_change():
    s, b, a = _series(-0.3)
    ev = object_temporal_evidence(s, b, a, "NDVI")
    assert ev["status"] == "persistent"
    assert ev["within_seasonal_envelope"] is False


def test_object_temporal_transient_change():
    s, b, a = _series(-0.3, revert=True)
    assert object_temporal_evidence(s, b, a, "NDVI")["status"] == "transient"


def test_seasonal_change_is_within_envelope():
    s, b, a = _series(0.0)
    ev = object_temporal_evidence(s, b, a, "NDVI")
    assert ev["within_seasonal_envelope"] is True


def test_missing_later_observations_gives_insufficient_data():
    s, b, a = _series(-0.3, missing=True)
    assert object_temporal_evidence(s, b, a, "NDVI")["status"] == "insufficient_data"


def test_change_inside_seasonal_variability_is_not_diagnostic():
    """A lasting step smaller than the natural seasonal scatter must not be called transient (or persistent)."""
    rng = np.random.default_rng(4)
    s, b, a = _series(-0.1)
    for x in s:  # noisy crop-like baseline: scatter ~0.12 >> the 0.1 step
        x["value"] += float(rng.normal(0, 0.12))
    ev = object_temporal_evidence(s, b, a, "NDVI")
    assert abs(ev["after_date_z"]) < 3
    assert ev["status"] == "not_diagnostic"
    assert "seasonal variability" in ev["reason"]


def test_not_diagnostic_neither_corroborates_nor_contradicts():
    from terramind.ai.evidence import PolicyConfig, assess

    eq = {"level": "high", "score": 0.95}
    cfg = PolicyConfig(tau_supported=0.5, tau_reject=0.1)
    status, _ = assess(0.8, eq, [], {"status": "not_diagnostic"}, None, cfg)
    assert status == "supported"
