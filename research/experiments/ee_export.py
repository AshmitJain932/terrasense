"""Export extra change-detection training pairs from Google Earth Engine.

Each pair is one small area (default 384 x 384 pixels at 10 m = 3.84 km square) seen in two years:

* imagery: Sentinel-2 L1C (``COPERNICUS/S2_HARMONIZED``, all 13 bands, the processing level of OSCD and of the
  detector), one per-pixel **median of cloud-masked scenes** per year. Clouds are masked with Cloud Score+
  (``GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED``, ``cs_cdf``). Medians are real observed values per pixel, but a
  composite is smoother than the single scenes OSCD uses: that is a known domain difference, recorded per pair.
* labels: Open Buildings 2.5D Temporal (``GOOGLE/Research/open-buildings-temporal/v1``, Sirko et al. 2023,
  CC BY 4.0 / ODbL). A 10 m pixel is **change** when its built fraction (share of sub-pixels whose building
  presence is >= ``presence_threshold``) is >= ``new_min`` in year B and <= ``old_max`` in year A, i.e. a building
  appeared. Everything else is "no change". This is narrower than OSCD's "urban change" (roads, cleared land and
  construction sites without a finished building are labelled "no change" here), and the presence score is
  uncalibrated model output, not survey truth: these labels are noisy.

Coverage of Open Buildings Temporal: Africa, South Asia, South-East Asia, Latin America and the Caribbean.
Areas within ``OSCD_EXCLUSION_KM`` of any OSCD city are refused, so OSCD validation and test cities stay unseen.

Output (``--extra-data`` format of train_change_models.py): one ``<name>.npz`` per area with ``image1``/``image2``
(13, H, W) uint16 in OSCD band order and ``mask`` (H, W) uint8 {0, 1}; plus ``manifest.json`` describing every pair
(location, grid, years, scene counts, label rule, quality figures, sources and licences).

The pure helpers (grid, exclusion, label rule, conversion) are tested in tests/ml/test_ee_export.py. The Earth
Engine part needs an authenticated ``ee`` module and is run from notebooks/colab_earth_engine_extra_data.ipynb.
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from dataclasses import asdict, dataclass

import numpy as np

# Earth Engine names of the 13 Sentinel-2 L1C bands, in OSCD order (B01 ... B12 incl. B10).
EE_S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]

S2_COLLECTION = "COPERNICUS/S2_HARMONIZED"
CLOUD_SCORE_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
BUILDINGS_COLLECTION = "GOOGLE/Research/open-buildings-temporal/v1"

SOURCES = {
    "imagery": {
        "collection": S2_COLLECTION,
        "terms": "Copernicus Sentinel data, Sentinel Data Legal Notice (free, attribution)",
        "attribution": "Contains modified Copernicus Sentinel data",
    },
    "cloud_mask": {
        "collection": CLOUD_SCORE_COLLECTION,
        "licence": "CC-BY-4.0",
        "citation": "Pasquarella et al. 2023, CVPR Workshops (EarthVision), doi:10.1109/CVPRW59228.2023.00206",
    },
    "labels": {
        "collection": BUILDINGS_COLLECTION,
        "licence": "CC-BY-4.0 or ODbL-1.0 (user's choice)",
        "citation": "Sirko et al. 2023, High-Resolution Building and Road Detection from Sentinel-2, arXiv:2310.11622",
    },
}

# Approximate centres of the 24 OSCD cities (14 train incl. the 3 validation cities, 10 test). The HF mirror
# anonymises training cities (train_00 ...), so every OSCD city is excluded, not only validation and test ones.
OSCD_CITY_CENTRES = {
    "abudhabi": (24.45, 54.38),
    "aguasclaras": (-15.84, -48.03),
    "beihai": (21.48, 109.12),
    "beirut": (33.89, 35.50),
    "bercy": (48.835, 2.38),
    "bordeaux": (44.84, -0.58),
    "cupertino": (37.32, -122.03),
    "hongkong": (22.32, 114.17),
    "mumbai": (19.08, 72.88),
    "nantes": (47.22, -1.55),
    "paris": (48.86, 2.35),
    "pisa": (43.72, 10.40),
    "rennes": (48.11, -1.68),
    "saclay_e": (48.73, 2.17),
    "brasilia": (-15.79, -47.88),
    "chongqing": (29.56, 106.55),
    "dubai": (25.20, 55.27),
    "lasvegas": (36.17, -115.14),
    "milano": (45.46, 9.19),
    "montpellier": (43.61, 3.88),
    "norcia": (42.79, 13.09),
    "rio": (-22.91, -43.17),
    "saclay_w": (48.72, 2.13),
    "valencia": (39.47, -0.38),
}
OSCD_EXCLUSION_KM = 50.0

# Default areas: fast-growing city edges inside Open Buildings Temporal coverage, spread over 4 continents and
# away from every OSCD city. Centres are approximate; an area with no buildings data or too much missing
# imagery is skipped and reported, never filled in.
DEFAULT_AREAS = {
    # Africa
    "lagos_lekki": (6.45, 3.60),
    "lagos_ikorodu": (6.62, 3.51),
    "abuja_kubwa": (9.15, 7.33),
    "accra_kasoa": (5.53, -0.42),
    "abidjan_bingerville": (5.36, -3.89),
    "dakar_diamniadio": (14.72, -17.18),
    "ouagadougou_east": (12.37, -1.45),
    "nairobi_kitengela": (-1.48, 36.96),
    "nairobi_ruiru": (-1.15, 36.96),
    "addis_ababa_east": (9.00, 38.88),
    "kigali_east": (-1.95, 30.15),
    "kampala_kira": (0.40, 32.64),
    "dar_es_salaam_west": (-6.85, 39.15),
    "lusaka_east": (-15.40, 28.40),
    "luanda_south": (-8.95, 13.20),
    "kinshasa_east": (-4.40, 15.45),
    "cairo_new_capital": (30.02, 31.75),
    "cairo_6th_october": (29.95, 30.95),
    "casablanca_bouskoura": (33.45, -7.65),
    # South Asia
    "dhaka_purbachal": (23.85, 90.50),
    "delhi_gurugram": (28.42, 77.05),
    "delhi_noida_ext": (28.60, 77.45),
    "bengaluru_north": (13.10, 77.60),
    "hyderabad_west": (17.45, 78.30),
    "chennai_south": (12.85, 80.22),
    "ahmedabad_west": (23.05, 72.50),
    "kolkata_newtown": (22.58, 88.47),
    "karachi_east": (24.95, 67.25),
    "lahore_south": (31.40, 74.30),
    "kathmandu_valley": (27.70, 85.33),
    "colombo_east": (6.90, 79.95),
    # South-East Asia
    "hanoi_west": (21.00, 105.75),
    "ho_chi_minh_east": (10.80, 106.78),
    "phnom_penh": (11.55, 104.88),
    "jakarta_bsd": (-6.30, 106.65),
    "jakarta_bekasi": (-6.28, 107.05),
    "manila_cavite": (14.33, 120.95),
    "cebu": (10.33, 123.90),
    "bangkok_east": (13.72, 100.75),
    # Latin America
    "lima_north": (-11.90, -77.05),
    "bogota_soacha": (4.58, -74.22),
    "mexico_tecamac": (19.71, -98.97),
    "guadalajara_tlajomulco": (20.47, -103.43),
    "queretaro": (20.62, -100.40),
    "quito_east": (-0.20, -78.40),
    "santa_cruz_bolivia": (-17.80, -63.15),
    "asuncion": (-25.30, -57.55),
    "guatemala_city": (14.60, -90.52),
    "fortaleza": (-3.80, -38.55),
    "sao_paulo_west": (-23.55, -46.85),
}


@dataclass(frozen=True)
class ExportConfig:
    year_a: int = 2018
    year_b: int = 2023
    size_px: int = 384
    res_m: float = 10.0
    clear_threshold: float = 0.60  # Cloud Score+ cs_cdf; the catalog suggests 0.50-0.65
    max_scene_cloud_pct: float = 60.0  # scenes with more cloud are not even considered
    presence_threshold: float = 0.5  # building_presence (uncalibrated confidence) -> "building" sub-pixel
    label_scale_m: float = 2.0  # presence (0.5 m raster, ~4 m effective) is sampled at this scale before averaging
    new_min: float = 0.5  # built fraction in year B to call a 10 m pixel "new building"
    old_max: float = 0.1  # ... and at most this built fraction in year A
    max_invalid_frac: float = 0.02  # skip the area if more pixels than this lack clear imagery or labels

    def __post_init__(self):
        if not 2016 <= self.year_a < self.year_b <= 2023:
            raise ValueError("Open Buildings Temporal covers 2016-2023; need 2016 <= year_a < year_b <= 2023")
        if not 32 <= self.size_px <= 512:
            raise ValueError("size_px must be 32-512 (one Earth Engine request per area)")
        if not 0 <= self.old_max < self.new_min <= 1:
            raise ValueError("need 0 <= old_max < new_min <= 1")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def nearest_oscd_city(lat: float, lon: float) -> tuple[str, float]:
    return min(((c, haversine_km(lat, lon, *ll)) for c, ll in OSCD_CITY_CENTRES.items()), key=lambda t: t[1])


def check_area(name: str, lat: float, lon: float) -> None:
    """Refuse malformed names, impossible coordinates and anything near an OSCD city."""
    if not name or not all(ch.isalnum() or ch in "_-" for ch in name) or len(name) > 64:
        raise ValueError(f"area name {name!r}: use letters, digits, '_' or '-' (max 64)")
    if not (-80 <= lat <= 84 and -180 <= lon <= 180):
        raise ValueError(f"{name}: latitude/longitude out of range for UTM ({lat}, {lon})")
    city, km = nearest_oscd_city(lat, lon)
    if km < OSCD_EXCLUSION_KM:
        raise ValueError(f"{name}: {km:.0f} km from OSCD city {city} (< {OSCD_EXCLUSION_KM:g} km); not allowed")


def check_areas(areas: dict[str, tuple[float, float]], cfg: ExportConfig) -> None:
    """check_area for each, and no two areas close enough to overlap (pairs would share pixels)."""
    for name, (lat, lon) in areas.items():
        check_area(name, lat, lon)
    min_km = cfg.size_px * cfg.res_m / 1000 * math.sqrt(2)
    items = list(areas.items())
    for i, (n1, (la1, lo1)) in enumerate(items):
        for n2, (la2, lo2) in items[i + 1 :]:
            if haversine_km(la1, lo1, la2, lo2) < min_km:
                raise ValueError(f"areas {n1} and {n2} are closer than {min_km:.1f} km and could overlap")


def utm_epsg(lat: float, lon: float) -> int:
    zone = min(int((lon + 180) // 6) + 1, 60)
    return (32600 if lat >= 0 else 32700) + zone


def snap_grid(cx: float, cy: float, size_px: int, res_m: float) -> list[float]:
    """Affine transform [sx, 0, x0, 0, -sy, y0] of a size_px square centred on (cx, cy), aligned to res_m."""
    half = size_px * res_m / 2
    x0 = math.floor((cx - half) / res_m) * res_m
    y0 = math.floor((cy + half) / res_m) * res_m  # top edge
    return [res_m, 0.0, float(x0), 0.0, -res_m, float(y0)]


def band_names(year: int) -> list[str]:
    return [f"y{year}_{b}" for b in EE_S2_BANDS]


def change_mask(frac_a: np.ndarray, frac_b: np.ndarray, new_min: float, old_max: float) -> np.ndarray:
    """1 where a building appeared: built fraction <= old_max in year A and >= new_min in year B."""
    return ((frac_b >= new_min) & (frac_a <= old_max)).astype(np.uint8)


def to_pair(arr: np.ndarray, cfg: ExportConfig) -> tuple[dict, dict]:
    """Convert the structured array returned by computePixels into the npz arrays plus quality figures."""
    need = [*band_names(cfg.year_a), *band_names(cfg.year_b)]
    need += [f"{k}_{y}" for k in ("clear", "built", "cover") for y in (cfg.year_a, cfg.year_b)]
    names = set(arr.dtype.names or ())
    missing = [n for n in need if n not in names]
    if missing:
        raise ValueError(f"Earth Engine result is missing bands {missing}")

    def stack(year):
        x = np.stack([np.asarray(arr[n], dtype=np.float64) for n in band_names(year)])
        return np.clip(np.rint(np.nan_to_num(x, nan=0.0)), 0, 65535).astype(np.uint16)

    a, b = stack(cfg.year_a), stack(cfg.year_b)
    f = {k: np.nan_to_num(np.asarray(arr[k], dtype=np.float64), nan=0.0) for k in need[26:]}
    ya, yb = cfg.year_a, cfg.year_b
    # A pixel is unusable without a clear observation in both years or without label coverage in both years.
    invalid = (f[f"clear_{ya}"] < 1) | (f[f"clear_{yb}"] < 1) | (f[f"cover_{ya}"] < 0.99) | (f[f"cover_{yb}"] < 0.99)
    invalid |= (a == 0).all(0) | (b == 0).all(0)
    mask = change_mask(f[f"built_{ya}"], f[f"built_{yb}"], cfg.new_min, cfg.old_max)
    mask[invalid] = 0
    quality = {
        "invalid_frac": float(invalid.mean()),
        "change_frac": float(mask.mean()),
        "built_frac_a": float(f[f"built_{ya}"].mean()),
        "built_frac_b": float(f[f"built_{yb}"].mean()),
        "clear_obs_median_a": float(np.median(f[f"clear_{ya}"])),
        "clear_obs_median_b": float(np.median(f[f"clear_{yb}"])),
    }
    return {"image1": a, "image2": b, "mask": mask}, quality


# ----------------------------------------------------------------------------------------- Earth Engine graph
def _composite(ee, region, year: int, cfg: ExportConfig):
    scenes = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cfg.max_scene_cloud_pct))
        .linkCollection(ee.ImageCollection(CLOUD_SCORE_COLLECTION), ["cs_cdf"])
    )
    clear = scenes.map(lambda im: im.select(EE_S2_BANDS).updateMask(im.select("cs_cdf").gte(cfg.clear_threshold)))
    median = clear.median().rename(band_names(year))
    count = clear.select("B2").count().rename(f"clear_{year}")
    return median, count, scenes.size()


def _built_fraction(ee, region, year: int, crs: str, transform: list[float], cfg: ExportConfig):
    tiles = (
        ee.ImageCollection(BUILDINGS_COLLECTION)
        .filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .select("building_presence")
    )
    presence = tiles.mosaic()
    fine = presence.gte(cfg.presence_threshold).reproject(crs=crs, scale=cfg.label_scale_m)
    cover = presence.mask().reproject(crs=crs, scale=cfg.label_scale_m)
    max_px = int((cfg.res_m / cfg.label_scale_m) ** 2 * 4) + 4

    def to10(img):
        return img.reduceResolution(ee.Reducer.mean(), maxPixels=max_px).reproject(crs=crs, crsTransform=transform)

    built = to10(fine).unmask(0).rename(f"built_{year}")
    cov = to10(cover).unmask(0).rename(f"cover_{year}")
    return built, cov, tiles.size()


def export_area(ee, name: str, lat: float, lon: float, cfg: ExportConfig, out_dir: pathlib.Path) -> dict:
    """Fetch one area with a single computePixels request and write <name>.npz. Returns its manifest entry."""
    check_area(name, lat, lon)
    epsg = utm_epsg(lat, lon)
    crs = f"EPSG:{epsg}"
    cx, cy = ee.Geometry.Point([lon, lat]).transform(crs, 0.01).coordinates().getInfo()
    transform = snap_grid(cx, cy, cfg.size_px, cfg.res_m)
    side = cfg.size_px * cfg.res_m
    x0, y0 = transform[2], transform[5]
    region = ee.Geometry.Rectangle([x0, y0 - side, x0 + side, y0], crs, False)

    bands, counts = [], {}
    for y in (cfg.year_a, cfg.year_b):
        med, clear, n_scenes = _composite(ee, region, y, cfg)
        built, cover, n_tiles = _built_fraction(ee, region, y, crs, transform, cfg)
        bands += [med, clear, built, cover]
        counts[f"scenes_{y}"], counts[f"label_tiles_{y}"] = n_scenes, n_tiles
    counts = ee.Dictionary(counts).getInfo()
    entry = {"name": name, "lat": lat, "lon": lon, "crs": crs, "transform": transform, **counts}
    short = [k for k, v in counts.items() if v == 0]
    if short:
        return {**entry, "status": "skipped", "reason": f"no data: {', '.join(short)}"}

    image = ee.Image.cat(bands).toFloat()
    request = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": cfg.size_px, "height": cfg.size_px},
            "affineTransform": dict(
                zip(("scaleX", "shearX", "translateX", "shearY", "scaleY", "translateY"), transform)
            ),
            "crsCode": crs,
        },
    }
    t0 = time.time()
    arr = ee.data.computePixels(request)
    arrays, quality = to_pair(arr, cfg)
    entry.update(quality=quality, seconds=round(time.time() - t0, 1))
    if quality["invalid_frac"] > cfg.max_invalid_frac:
        return {**entry, "status": "skipped", "reason": f"{quality['invalid_frac']:.1%} of pixels unusable"}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", **arrays)
    return {**entry, "status": "ok", "file": f"{name}.npz"}


def write_manifest(out_dir: pathlib.Path, entries: list[dict], cfg: ExportConfig, extra: dict | None = None) -> None:
    manifest = {
        "format": "train_change_models.py --extra-data: image1/image2 (13,H,W) uint16 OSCD band order, mask (H,W)",
        "imagery": "per-pixel median of Cloud Score+ masked Sentinel-2 L1C scenes per calendar year",
        "label_rule": (
            f"change = built fraction >= {cfg.new_min} in {cfg.year_b} and <= {cfg.old_max} in {cfg.year_a}; "
            f"built = building_presence >= {cfg.presence_threshold} sampled at {cfg.label_scale_m} m"
        ),
        "config": asdict(cfg),
        "sources": SOURCES,
        "oscd_exclusion_km": OSCD_EXCLUSION_KM,
        "areas": entries,
        **(extra or {}),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
