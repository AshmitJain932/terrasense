"""Earth Search reflectance scaling: the -0.1 BOA offset must be applied exactly once."""

from datetime import UTC, datetime

from terramind.providers import stac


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
