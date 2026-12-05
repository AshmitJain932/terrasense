from datetime import UTC, datetime

import numpy as np

from terramind.ai.sar import despeckle_db, sar_object_evidence


def d(m, day=1):
    return datetime(2021, m, day, tzinfo=UTC)


def setup(delta):
    rng = np.random.default_rng(0)
    lr = rng.normal(0, 0.5, (60, 60))
    obj = np.zeros((60, 60), bool)
    obj[20:30, 20:30] = True
    lr[obj] += delta
    return obj, lr, np.ones((60, 60), bool)


G = {"relative_orbit": 34, "orbit_state": "descending"}


def test_agree_for_builtup_increase():
    obj, lr, aoi = setup(4.0)
    ev = sar_object_evidence(
        obj, lr, "vegetation_to_built_or_bare", {**G, "date": d(1)}, {**G, "date": d(6)}, d(2), d(5), aoi
    )
    assert ev["agreement"] == "agree"


def test_disagree_when_no_change_over_covering_interval():
    obj, lr, aoi = setup(0.0)
    ev = sar_object_evidence(obj, lr, "water_increase", {**G, "date": d(1)}, {**G, "date": d(6)}, d(2), d(5), aoi)
    assert ev["agreement"] == "disagree"


def test_not_comparable_geometry_and_interval():
    obj, lr, aoi = setup(4.0)
    ev = sar_object_evidence(
        obj,
        lr,
        "water_increase",
        {**G, "date": d(1)},
        {"relative_orbit": 99, "orbit_state": "ascending", "date": d(6)},
        d(2),
        d(5),
        aoi,
    )
    assert ev["agreement"] == "not_comparable"
    ev = sar_object_evidence(obj, lr, "water_increase", {**G, "date": d(7)}, {**G, "date": d(9)}, d(2), d(5), aoi)
    assert ev["agreement"] == "not_comparable"


def test_not_diagnostic_for_vegetation():
    obj, lr, aoi = setup(4.0)
    ev = sar_object_evidence(obj, lr, "vegetation_gain", {**G, "date": d(1)}, {**G, "date": d(6)}, d(2), d(5), aoi)
    assert ev["agreement"] == "not_diagnostic"


def test_despeckle_preserves_mean_level():
    db = np.full((30, 30), -10.0)
    assert np.allclose(despeckle_db(db)[5:-5, 5:-5], -10.0, atol=1e-6)
