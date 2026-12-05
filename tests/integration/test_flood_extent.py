"""Water-extent endpoint: S2 + S1 fusion keeps disagreement and refuses to call non-coincident agreement corroboration.

TEST FIXTURE ONLY: the rasters below are synthetic and exist to exercise the mechanics, not to measure accuracy
(accuracy is measured on Sen1Floods11 in research/exp3_cross_sensor.md)."""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import shape

from terramind.geo.grid import to_crs
from tests.conftest import AOI, register
from tests.integration.conftest import S2_BANDS, upload


def _geo():
    g = to_crs(shape(AOI), 4326, 32643)
    l, b, r, t = g.bounds
    l, t = l - 400, t + 400
    n = int((max(r - l, t - b) + 800) // 10)
    return from_origin(l, t, 10, 10), n


def _write(path, arr, dtype, nodata):
    tr, n = _geo()
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=n,
        height=n,
        count=arr.shape[0],
        dtype=dtype,
        crs="EPSG:32643",
        transform=tr,
        nodata=nodata,
    ) as ds:
        ds.write(arr.astype(dtype))


def _scenes(tmp_path):
    _, n = _geo()
    land = np.array([0.04, 0.07, 0.05, 0.12, 0.25, 0.30, 0.33, 0.35, 0.20, 0.10])
    water = np.array([0.06, 0.08, 0.05, 0.04, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01])
    s2 = np.repeat(land[:, None, None], n, 1).repeat(n, 2)
    c = n // 2
    s2[:, c - 30 : c + 10, c - 30 : c + 10] = water[:, None, None]  # water body seen by both sensors
    s2 = s2 + np.random.default_rng(0).normal(0, 0.003, s2.shape)
    _write(tmp_path / "s2.tif", np.clip(s2 * 10000, 1, 10000), "uint16", 0)
    vv = np.full((n, n), -8.0) + np.random.default_rng(1).normal(0, 0.5, (n, n))
    vv[c - 30 : c + 10, c - 30 : c + 10] = -22.0  # agrees with optical water
    vv[c + 20 : c + 45, c + 20 : c + 45] = -21.0  # SAR-only dark patch (e.g. tarmac): disputed
    vh = vv - 6
    _write(tmp_path / "s1.tif", np.stack([vv, vh]), "float32", -9999)
    return tmp_path / "s2.tif", tmp_path / "s1.tif"


def _setup(client, tmp_path, s1_when):
    h = register(client)
    p = client.post("/api/projects", headers=h, json={"name": "Flood", "domain": "disaster"}).json()
    a = client.post(f"/api/projects/{p['id']}/areas", headers=h, json={"name": "Basin", "geometry": AOI}).json()
    s2p, s1p = _scenes(tmp_path)
    o = upload(client, h, a["id"], s2p, "2024-08-01T05:30:00Z", bands=S2_BANDS)
    s = upload(client, h, a["id"], s1p, s1_when, bands="VV,VH", sensor="sentinel-1", scale="1")
    assert o.status_code == 201, o.text
    assert s.status_code == 201, s.text
    return h, a, o.json(), s.json()


def test_water_extent_corroboration_and_disputes(client, tmp_path):
    h, a, o, s = _setup(client, tmp_path, "2024-08-02T00:45:00Z")
    url = f"/api/areas/{a['id']}/water-extent?optical_asset_id={o['id']}&sar_asset_id={s['id']}"
    r = client.get(url, headers=h)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["comparability"] == "near_coincident" and j["gap_days"] < 1
    sm = j["summary_km2"]
    assert sm["corroborated_water"] > 0.1  # ~40x40 px = 0.16 km2
    assert sm["disputed_sar_water"] > 0.03  # the SAR-only dark patch is kept as a dispute
    # only the 1-2 px edge ring blurred by the 5x5 SAR despeckle (~0.02 km2), not the water body itself
    assert sm["disputed_optical_water"] < 0.03
    assert 0.5 < sm["water_corroborated_share"] <= 1
    png = client.get(url + "&format=png", headers=h)
    assert png.status_code == 200 and png.content[:8] == b"\x89PNG\r\n\x1a\n"
    # wrong roles of assets are rejected
    bad = client.get(f"/api/areas/{a['id']}/water-extent?optical_asset_id={s['id']}&sar_asset_id={o['id']}", headers=h)
    assert bad.status_code == 422
    # another organisation cannot read it
    other = register(client, email="other@example.org")
    assert client.get(url, headers=other).status_code == 404


def test_non_coincident_pair_is_not_corroboration(client, tmp_path):
    h, a, o, s = _setup(client, tmp_path, "2024-08-12T00:45:00Z")
    j = client.get(
        f"/api/areas/{a['id']}/water-extent?optical_asset_id={o['id']}&sar_asset_id={s['id']}", headers=h
    ).json()
    assert j["comparability"] == "not_comparable"
    assert j["summary_km2"]["water_corroborated_share"] is None
    assert any("NOT reported as corroboration" in n for n in j["notes"])
