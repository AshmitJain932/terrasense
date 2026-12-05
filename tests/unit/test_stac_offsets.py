"""Earth Search reflectance scaling: the -0.1 BOA offset must be applied exactly once."""

from datetime import UTC, datetime

import numpy as np

from terramind.providers import stac
from terramind.providers.stac import offset_already_in_data


def _feature(offset_applied):
    rb = [{"scale": 0.0001, "offset": -0.1, "nodata": 0}]
    assets = {k: {"href": f"s3://sentinel-cogs/x/{k}.tif", "raster:bands": rb} for k in stac.S2_ASSET_FOR_BAND.values()}
    assets["scl"] = {"href": "s3://sentinel-cogs/x/SCL.tif", "raster:bands": [{"nodata": 0}]}
    props = {"datetime": "2024-02-06T05:30:00Z", "eo:cloud_cover": 1.0, "s2:processing_baseline": "05.10"}
    if offset_applied is not None:
        props["earthsearch:boa_offset_applied"] = offset_applied
    return {
        "id": "S2A_TEST",
        "geometry": {"type": "Point", "coordinates": [0, 0]},
        "assets": assets,
        "properties": props,
    }


def _search(monkeypatch, feats):
    monkeypatch.setattr(stac, "_stac_search", lambda url, body, n: feats)
    return stac.EarthSearchSentinel2().search({}, datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 3, 1, tzinfo=UTC))


def test_offset_not_reapplied_when_provider_already_applied_it(monkeypatch):
    (s,) = _search(monkeypatch, [_feature(True)])
    assert all(s.assets[b]["offset"] == 0.0 for b in stac.S2_ASSET_FOR_BAND)
    assert s.assets["B04"]["scale"] == 0.0001
    assert s.properties["earthsearch:boa_offset_applied"] is True


def test_offset_applied_when_provider_did_not(monkeypatch):
    for flag in (False, None):
        (s,) = _search(monkeypatch, [_feature(flag)])
        assert all(s.assets[b]["offset"] == -0.1 for b in stac.S2_ASSET_FOR_BAND)


# --- data-based guard against a double-applied BOA offset (DECISIONS.md D15) --------------------------------------
BANDS = ["B02", "B03", "B04", "B08"]


def _scene(shift: float, n: int = 64, seed: int = 0) -> np.ndarray:
    """Plausible BOA reflectance (land 0.03-0.25) with ``shift`` added, e.g. -0.1 for a double offset."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(0.03, 0.25, (len(BANDS), n, n)) + shift).astype(np.float32)


def test_correct_offset_is_kept():
    clear = np.ones((64, 64), bool)
    assert not offset_already_in_data(_scene(0.0), BANDS, clear, [-0.1] * 4)


def test_double_offset_is_detected():
    clear = np.ones((64, 64), bool)
    assert offset_already_in_data(_scene(-0.1), BANDS, clear, [-0.1] * 4)


def test_no_offset_requested_means_nothing_to_undo():
    clear = np.ones((64, 64), bool)
    assert not offset_already_in_data(_scene(-0.1), BANDS, clear, [0.0] * 4)


def test_too_few_clear_pixels_trusts_metadata():
    clear = np.zeros((64, 64), bool)
    clear[:10, :10] = True  # 100 px < 1,000
    assert not offset_already_in_data(_scene(-0.1), BANDS, clear, [-0.1] * 4)


def test_dark_water_minority_does_not_trigger():
    d = _scene(0.0)
    d[:, :2, :] = -0.01  # ~3% of pixels slightly negative (noise over dark water)
    assert not offset_already_in_data(d, BANDS, np.ones((64, 64), bool), [-0.1] * 4)
