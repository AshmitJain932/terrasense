"""Earth Engine exporter: the parts that run without Earth Engine (grid, exclusion, label rule, conversion)."""

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

from terramind.ai.data import ChangePair, sample_patches

EXP = pathlib.Path(__file__).resolve().parents[2] / "research/experiments"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


ee_export = _load("ee_export")


def test_default_areas_are_valid_and_far_from_every_oscd_city():
    cfg = ee_export.ExportConfig()
    ee_export.check_areas(ee_export.DEFAULT_AREAS, cfg)
    assert len(ee_export.DEFAULT_AREAS) >= 40
    assert len(ee_export.OSCD_CITY_CENTRES) == 24  # 14 training (incl. validation) + 10 test cities


def test_areas_near_oscd_cities_or_each_other_are_refused():
    cfg = ee_export.ExportConfig()
    with pytest.raises(ValueError, match="OSCD city rio"):
        ee_export.check_area("rio_west", -22.95, -43.35)
    with pytest.raises(ValueError, match="OSCD city brasilia"):
        ee_export.check_area("brasilia_n", -15.70, -47.90)
    with pytest.raises(ValueError, match="could overlap"):
        ee_export.check_areas({"a": (6.45, 3.60), "b": (6.46, 3.61)}, cfg)
    for bad in ("../x", "a b", "", "x" * 65):
        with pytest.raises(ValueError):
            ee_export.check_area(bad, 6.45, 3.60)
    with pytest.raises(ValueError):
        ee_export.check_area("polar", 85.0, 0.0)


def test_config_rejects_years_outside_open_buildings_temporal():
    with pytest.raises(ValueError):
        ee_export.ExportConfig(year_a=2015)
    with pytest.raises(ValueError):
        ee_export.ExportConfig(year_a=2023, year_b=2023)
    with pytest.raises(ValueError):
        ee_export.ExportConfig(new_min=0.1, old_max=0.2)


def test_utm_and_grid_alignment():
    assert ee_export.utm_epsg(6.45, 3.60) == 32631
    assert ee_export.utm_epsg(-23.55, -46.85) == 32723
    t = ee_export.snap_grid(543_217.3, 712_904.8, 384, 10.0)
    sx, _, x0, _, sy, y0 = t
    assert (sx, sy) == (10.0, -10.0) and x0 % 10 == 0 and y0 % 10 == 0
    assert abs((x0 + 1920) - 543_217.3) < 10 and abs((y0 - 1920) - 712_904.8) < 10


def test_change_mask_rule():
    a = np.array([0.0, 0.05, 0.3, 0.0, 0.6])
    b = np.array([0.8, 0.5, 0.9, 0.2, 0.9])
    assert ee_export.change_mask(a, b, 0.5, 0.1).tolist() == [1, 1, 0, 0, 0]


def _fake_result(cfg, h=48, w=48, seed=0):
    rng = np.random.default_rng(seed)
    names = [*ee_export.band_names(cfg.year_a), *ee_export.band_names(cfg.year_b)]
    names += [f"{k}_{y}" for k in ("clear", "built", "cover") for y in (cfg.year_a, cfg.year_b)]
    arr = np.zeros((h, w), dtype=[(n, "<f4") for n in names])
    for n in names[:26]:
        arr[n] = rng.uniform(500, 3000, (h, w))
    for y in (cfg.year_a, cfg.year_b):
        arr[f"clear_{y}"] = 5
        arr[f"cover_{y}"] = 1.0
    arr[f"built_{cfg.year_b}"][10:20, 10:20] = 0.8  # a new building
    arr[f"built_{cfg.year_a}"][30:40, 30:40] = 0.9  # an old one, still there
    arr[f"built_{cfg.year_b}"][30:40, 30:40] = 0.9
    return arr


def test_to_pair_round_trips_through_the_training_loader(tmp_path):
    cfg = ee_export.ExportConfig(size_px=48)
    arr = _fake_result(cfg)
    arrays, q = ee_export.to_pair(arr, cfg)
    assert arrays["image1"].shape == (13, 48, 48) and arrays["image1"].dtype == np.uint16
    assert arrays["mask"].sum() == 100 and arrays["mask"][30:40, 30:40].sum() == 0
    assert q["invalid_frac"] == 0 and abs(q["change_frac"] - 100 / 48**2) < 1e-9
    np.savez_compressed(tmp_path / "area.npz", **arrays)
    ee_export.write_manifest(tmp_path, [{"name": "area", "status": "ok"}], cfg)
    assert json.loads((tmp_path / "manifest.json").read_text())["config"]["year_b"] == cfg.year_b
    pairs = _load("train_change_models").load_extra([str(tmp_path)])
    assert len(pairs) == 1 and pairs[0].name == "extra:area" and pairs[0].image1.shape == (10, 48, 48)


def test_to_pair_never_labels_change_where_imagery_or_labels_are_missing():
    cfg = ee_export.ExportConfig(size_px=48)
    arr = _fake_result(cfg)
    arr[f"clear_{cfg.year_a}"][10:15, 10:20] = 0  # no clear scene in year A
    arr[f"cover_{cfg.year_b}"][15:20, 10:12] = 0.0  # no label coverage in year B
    arrays, q = ee_export.to_pair(arr, cfg)
    assert arrays["mask"][10:15, 10:20].sum() == 0 and arrays["mask"][15:20, 10:12].sum() == 0
    assert q["invalid_frac"] == pytest.approx((50 + 10) / 48**2)
    with pytest.raises(ValueError, match="missing bands"):
        ee_export.to_pair(arr[["y2018_B1"]], cfg)


def test_sample_patches_respects_weights():
    rng = np.random.default_rng(0)
    big = ChangePair(
        "big", np.zeros((10, 64, 64), np.float32), np.zeros((10, 64, 64), np.float32), np.zeros((64, 64), np.uint8)
    )
    small = ChangePair(
        "small", np.ones((10, 32, 32), np.float32), np.ones((10, 32, 32), np.float32), np.zeros((32, 32), np.uint8)
    )
    norm = [(p.image1, p.image2) for p in (big, small)]
    A, _, _ = sample_patches([big, small], 200, 32, rng, normed=norm, weights=[0.0, 1.0])
    assert (A == 1).all()  # every patch came from "small"


class _Obj:
    """Stands in for any Earth Engine object: every method returns another stand-in; getInfo returns ``info``."""

    def __init__(self, info=None):
        self.info = info

    def __getattr__(self, name):
        return lambda *a, **k: _Obj(self.info)

    def getInfo(self):
        return self.info


class _FakeEE:
    def __init__(self, cfg, n_scenes=5, invalid=False):
        self.requests, self.cfg, self.n, self.invalid = [], cfg, n_scenes, invalid
        self.Geometry = type(
            "G",
            (),
            {
                "Point": staticmethod(lambda c: _Obj([543_217.3, 712_904.8])),
                "Rectangle": staticmethod(lambda *a, **k: _Obj()),
            },
        )
        self.ImageCollection = lambda *a, **k: _Obj()
        self.Filter = type("F", (), {"lt": staticmethod(lambda *a: _Obj())})
        self.Reducer = type("R", (), {"mean": staticmethod(lambda: _Obj())})
        self.Image = type("I", (), {"cat": staticmethod(lambda bands: _Obj())})
        self.Dictionary = lambda d: _Obj({k: self.n for k in d})
        self.data = type("D", (), {"computePixels": staticmethod(self._pixels)})

    def _pixels(self, request):
        self.requests.append(request)
        arr = _fake_result(self.cfg, self.cfg.size_px, self.cfg.size_px)
        if self.invalid:
            arr[f"cover_{self.cfg.year_a}"] = 0.0
        return arr


def test_export_area_control_flow_with_a_stand_in_for_earth_engine(tmp_path):
    cfg = ee_export.ExportConfig(size_px=48)
    fake = _FakeEE(cfg)
    e = ee_export.export_area(fake, "lagos_lekki", 6.45, 3.60, cfg, tmp_path)
    assert e["status"] == "ok" and (tmp_path / "lagos_lekki.npz").exists()
    grid = fake.requests[0]["grid"]
    assert fake.requests[0]["fileFormat"] == "NUMPY_NDARRAY"
    assert grid["dimensions"] == {"width": 48, "height": 48} and grid["crsCode"] == "EPSG:32631"
    assert grid["affineTransform"]["scaleY"] == -10.0 and grid["affineTransform"]["translateX"] % 10 == 0
    assert e["quality"]["change_frac"] > 0
    # no scenes / no label tiles: skipped before any pixels are requested
    none = _FakeEE(cfg, n_scenes=0)
    e = ee_export.export_area(none, "a1", 6.45, 3.60, cfg, tmp_path / "x")
    assert e["status"] == "skipped" and not none.requests and not (tmp_path / "x").exists()
    # labels missing everywhere: skipped, nothing written
    e = ee_export.export_area(_FakeEE(cfg, invalid=True), "a2", 6.45, 3.60, cfg, tmp_path / "y")
    assert e["status"] == "skipped" and "unusable" in e["reason"] and not (tmp_path / "y").exists()
    with pytest.raises(ValueError, match="OSCD"):
        ee_export.export_area(fake, "rio", -22.91, -43.17, cfg, tmp_path)
