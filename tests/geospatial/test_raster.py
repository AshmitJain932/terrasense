import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from terramind.geo.grid import Grid, area_mask, grid_for_area, utm_epsg_for, validate_polygon_geojson
from terramind.geo.quality import apply_shift, estimate_shift, heuristic_cloud_shadow, masks_from_scl
from terramind.geo.raster import RasterValidationError, inspect_raster, read_to_grid, sanitise_tags


def _write(p, arr, crs="EPSG:32643", tr=None, nodata=None, tags=None):
    arr = arr if arr.ndim == 3 else arr[None]
    tr = tr or from_origin(300000, 2100000, 10, 10)
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=arr.shape[2],
        height=arr.shape[1],
        count=arr.shape[0],
        dtype=arr.dtype.name,
        crs=crs,
        transform=tr,
        nodata=nodata,
    ) as ds:
        ds.write(arr)
        if tags:
            ds.update_tags(**tags)
    return p


def test_inspect_valid(tmp_path):
    p = _write(
        tmp_path / "a.tif", np.ones((3, 50, 60), np.uint16), tags={"NOTE": "<script>alert(1)</script>; rm -rf /"}
    )
    info = inspect_raster(p)
    assert info.width == 60 and info.height == 50 and info.count == 3
    assert info.resolution_m == pytest.approx(10)
    assert "<" not in info.tags["NOTE"] and ">" not in info.tags["NOTE"]


def test_inspect_rejects_missing_crs(tmp_path):
    p = tmp_path / "nocrs.tif"
    with rasterio.open(p, "w", driver="GTiff", width=10, height=10, count=1, dtype="uint8") as ds:
        ds.write(np.ones((1, 10, 10), np.uint8))
    with pytest.raises(RasterValidationError, match="coordinate reference system|georeferencing"):
        inspect_raster(p)


def test_inspect_rejects_non_tiff_and_truncated(tmp_path):
    p = tmp_path / "x.tif"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    with pytest.raises(RasterValidationError, match="magic"):
        inspect_raster(p)
    good = _write(tmp_path / "g.tif", np.random.default_rng(0).integers(0, 1000, (1, 300, 300)).astype(np.uint16))
    data = good.read_bytes()
    t = tmp_path / "trunc.tif"
    t.write_bytes(data[: len(data) // 3])
    with pytest.raises(RasterValidationError):
        inspect_raster(t)


def test_inspect_rejects_oversize(tmp_path):
    p = _write(tmp_path / "big.tif", np.zeros((1, 200, 200), np.uint8))
    with pytest.raises(RasterValidationError, match="too large"):
        inspect_raster(p, max_pixels=100 * 100)


def test_reprojection_between_crs_preserves_values(tmp_path):
    # a raster in EPSG:4326 with a left/right step; resample onto a UTM grid and check the step location
    lon0, lat0, res = 73.0, 19.05, 0.0001
    arr = np.zeros((1, 600, 600), np.float32)
    arr[:, :, 300:] = 1.0
    p = _write(tmp_path / "geo.tif", arr, crs="EPSG:4326", tr=from_origin(lon0, lat0, res, res))
    g = box(73.01, 19.01, 73.05, 19.04)
    grid = grid_for_area(g, utm_epsg_for(73.03, 19.02))
    out, valid = read_to_grid(str(p), grid)
    assert valid.mean() > 0.9
    from pyproj import Transformer

    tr = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    rows, cols = np.mgrid[0 : grid.height : 7, 0 : grid.width : 7]
    xs = grid.transform.c + (cols + 0.5) * grid.res
    ys = grid.transform.f - (rows + 0.5) * grid.res
    lon, _ = tr.transform(xs, ys)
    expect = (lon >= lon0 + 300 * res).astype(float)
    got = out[0][rows, cols]
    far = np.abs(lon - (lon0 + 300 * res)) > 2 * res  # ignore pixels straddling the edge
    assert np.mean(np.abs(got[far] - expect[far]) < 0.01) > 0.99


def test_resolution_normalisation_20m_to_10m(tmp_path):
    arr = np.arange(100, dtype=np.float32).reshape(1, 10, 10)
    p = _write(tmp_path / "r20.tif", arr, tr=from_origin(300000, 2100000, 20, 20))
    grid = Grid("EPSG:32643", from_origin(300000, 2100000, 10, 10), 20, 20)
    from rasterio.enums import Resampling

    out, valid = read_to_grid(str(p), grid, resampling=Resampling.nearest)
    assert valid.all() and out.shape == (1, 20, 20)
    assert out[0, 0, 0] == 0 and out[0, 1, 1] == 0 and out[0, 2, 2] == 11


def test_area_outside_raster_is_nodata(tmp_path):
    p = _write(tmp_path / "small.tif", np.ones((1, 10, 10), np.float32))
    grid = Grid("EPSG:32643", from_origin(300000 + 5000, 2100000, 10, 10), 10, 10)
    out, valid = read_to_grid(str(p), grid)
    assert not valid.any() and np.isnan(out).all()


@pytest.mark.parametrize(
    "geom,msg",
    [
        ({"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}, "invalid polygon"),
        ({"type": "Point", "coordinates": [0, 0]}, "single Polygon"),
        ({"type": "Polygon", "coordinates": [[[0, 0], [0.0001, 0], [0.0001, 0.0001], [0, 0]]]}, "too small"),
        ({"type": "Polygon", "coordinates": [[[200, 0], [201, 0], [201, 1], [200, 0]]]}, "lon/lat"),
        ({"type": "Polygon", "coordinates": [[[-179, 0], [179, 0], [179, 1], [-179, 0]]]}, "antimeridian|exceeds"),
        ({"type": "Polygon", "coordinates": "garbage"}, "malformed"),
        ({"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]}, "exceeds"),
    ],
)
def test_polygon_validation(geom, msg):
    with pytest.raises(ValueError, match=msg):
        validate_polygon_geojson(geom)


def test_grid_snapping_and_mask():
    g = box(73.05, 18.98, 73.07, 18.995)
    grid = grid_for_area(g, 32643)
    assert grid.transform.c % 10 == 0 and grid.transform.f % 10 == 0
    m = area_mask(grid, g)
    assert 0.8 < m.mean() <= 1.0
    with pytest.raises(ValueError, match="too large"):
        grid_for_area(box(70, 15, 75, 20), 32643)


def test_phase_correlation_recovers_shift():
    rng = np.random.default_rng(1)
    from scipy import ndimage

    ref = ndimage.gaussian_filter(rng.random((200, 200)), 2).astype(np.float32)
    mov = apply_shift(ref, 1.6, -0.8)
    est = estimate_shift(ref, mov, np.ones_like(ref, bool) & np.isfinite(mov))
    assert est["reliable"]
    assert abs(est["dx"] - (-1.6)) < 0.25 and abs(est["dy"] - 0.8) < 0.25
    back = apply_shift(mov, est["dx"], est["dy"])
    ok = np.isfinite(back)
    assert np.abs(back[ok][5000:] - ref[ok][5000:]).mean() < 0.01


def test_scl_and_heuristic_masks():
    scl = np.array([[0, 3, 4, 8], [9, 10, 11, 6]], np.float32)
    m = masks_from_scl(scl)
    assert m["nodata"][0, 0] and m["shadow"][0, 1] and not m["cloud"][0, 2]
    assert m["cloud"][0, 3] and m["cloud"][1, 0] and m["cloud"][1, 1] and m["snow"][1, 2] and m["water"][1, 3]
    img = {
        k: np.full((40, 40), v, np.float32) for k, v in dict(B02=0.05, B03=0.07, B04=0.06, B08=0.3, B11=0.18).items()
    }
    for k in ("B02", "B03", "B04"):
        img[k][:15, :15] = 0.5  # 225 px cloud: bright, flat, blue >= SWIR1
    img["B08"][:15, :15] = 0.5
    img["B11"][:15, :15] = 0.45
    for k, v in dict(B02=0.25, B03=0.26, B04=0.27, B08=0.29, B11=0.33).items():
        img[k][30:35, 30:35] = v  # 25 px bright new roof: must not be cloud (size guard)
    hm = heuristic_cloud_shadow(img)
    assert hm["cloud"][:15, :15].all() and not hm["cloud"][30:35, 30:35].any() and not hm["cloud"][20:28, 20:28].any()
    desert = dict(B02=0.22, B03=0.27, B04=0.33, B08=0.40, B11=0.50)  # bright sand: reflectance rises to SWIR
    hd = heuristic_cloud_shadow({k: np.full((40, 40), v, np.float32) for k, v in desert.items()})
    assert not hd["cloud"].any()


def test_sanitise_tags_bounds():
    t = sanitise_tags({f"k{i}": "x" * 1000 for i in range(100)})
    assert len(t) == 64 and all(len(v) <= 256 for v in t.values())


def test_polygon_vertex_limit():
    import math

    from terramind.geo.grid import validate_polygon_geojson

    ring = [
        [73 + 0.01 * math.cos(t / 3000 * 2 * math.pi), 19 + 0.01 * math.sin(t / 3000 * 2 * math.pi)]
        for t in range(3000)
    ]
    ring.append(ring[0])
    with pytest.raises(ValueError, match="vertices"):
        validate_polygon_geojson({"type": "Polygon", "coordinates": [ring]})
    assert validate_polygon_geojson({"type": "Polygon", "coordinates": [ring[::2] + [ring[0]]]}).is_valid
