"""STAC-based providers: Element84 Earth Search (Sentinel-2 L2A, Copernicus DEM) and Microsoft Planetary
Computer (Sentinel-1 RTC, Landsat C2 L2). No credentials required. Pixel data is read as windowed COG range
requests directly onto the analysis grid.

Provider terms: Copernicus Sentinel data are free and open (attribution: "Contains modified Copernicus Sentinel
data <year>"). Landsat: USGS public domain. Planetary Computer: see per-collection licences.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import httpx
import numpy as np
from rasterio.enums import Resampling

from ..config import get_settings
from ..geo.grid import Grid
from ..geo.quality import masks_from_scl
from ..geo.raster import read_to_grid
from .base import Materialised, ProviderUnavailable, SceneRef

UA = {"User-Agent": "TerraMind-Verify/0.1 (geospatial research software)"}
S2_ASSET_FOR_BAND = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B05": "rededge1",
    "B06": "rededge2",
    "B07": "rededge3",
    "B08": "nir",
    "B8A": "nir08",
    "B11": "swir16",
    "B12": "swir22",
}
KEEP_PROPS = (
    "platform",
    "eo:cloud_cover",
    "s2:processing_baseline",
    "earthsearch:boa_offset_applied",
    "view:sun_elevation",
    "view:sun_azimuth",
    "proj:epsg",
    "sat:orbit_state",
    "sat:relative_orbit",
    "sar:instrument_mode",
    "sar:polarizations",
    "landsat:wrs_path",
    "landsat:wrs_row",
    "s2:mgrs_tile",
    "grid:code",
    "mgrs:utm_zone",
)


log = logging.getLogger(__name__)

# Share of clear visible-band pixels allowed below NEG_REFLECTANCE before the BOA offset is judged to be present in
# the data already. Offset-coded DNs (baseline >= 04.00) store reflectance + 0.1, so after a correct -0.1 offset
# almost no clear pixel is below zero (0.0% in the scenes we checked). Earth Search items from early 2025 (S2B and
# S2C, ~2025-01-31 to 2025-03-07 over Mumbai) carry earthsearch:boa_offset_applied=false although their DNs were
# already harmonised; applying the offset made 20-56% of clear pixels negative. See docs/DECISIONS.md D15.
NEG_REFLECTANCE = -0.005
NEG_SHARE_LIMIT = 0.05
_VISIBLE = ("B02", "B03", "B04")


def offset_already_in_data(data: np.ndarray, bands: list[str], clear: np.ndarray, offsets: list[float]) -> bool:
    """True when a negative BOA offset was applied but the result is physically implausible (see NEG_SHARE_LIMIT).

    ``data`` is reflectance after the offset was applied. Needs at least 1,000 clear pixels to decide; otherwise the
    metadata is trusted. Limitation: the opposite error (offset present but flagged as applied) makes the data
    too bright by 0.1 and is not detected here.
    """
    idx = [i for i, b in enumerate(bands) if b in _VISIBLE and offsets[i] < 0]
    if len(idx) < 2 or int(clear.sum()) < 1000:
        return False
    shares = [float(np.mean(data[i][clear] < NEG_REFLECTANCE)) for i in idx]
    return float(np.median(shares)) > NEG_SHARE_LIMIT


def _parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def _stac_search(url: str, body: dict, max_items: int) -> list[dict]:
    if get_settings().offline_mode:
        raise ProviderUnavailable("offline mode: network providers are disabled")
    feats: list[dict] = []
    try:
        with httpx.Client(timeout=45, headers=UA) as c:
            nxt: dict | None = {"method": "POST", "href": f"{url}/search", "body": body}
            while nxt and len(feats) < max_items:
                for attempt in range(4):
                    try:
                        r = (
                            c.post(nxt["href"], json=nxt.get("body", body))
                            if nxt.get("method", "GET") == "POST"
                            else c.get(nxt["href"])
                        )
                        if r.status_code in (429, 502, 503, 504):
                            raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                        r.raise_for_status()
                        break
                    except (httpx.TransportError, httpx.HTTPStatusError):
                        if attempt == 3:
                            raise
                        time.sleep(1.5 * 2**attempt)
                js = r.json()
                feats += js.get("features", [])
                nxt = next((ln for ln in js.get("links", []) if ln.get("rel") == "next"), None)
    except (httpx.HTTPError, ValueError) as e:
        raise ProviderUnavailable(f"STAC search failed at {url}: {str(e)[:200]}") from None
    return feats[:max_items]


def _props(p: dict) -> dict:
    return {k: p[k] for k in KEEP_PROPS if k in p}


def _https(href: str) -> str:
    """Public S3 objects: s3://bucket/key -> https://bucket.s3.amazonaws.com/key (anonymous HTTPS range reads)."""
    if href.startswith("s3://"):
        bucket, _, key = href[5:].partition("/")
        return f"https://{bucket}.s3.amazonaws.com/{key}"
    return href


def _rb(asset: dict) -> dict:
    rb = (asset.get("raster:bands") or [{}])[0]
    return {
        "href": _https(asset["href"]),
        "scale": rb.get("scale", 1.0),
        "offset": rb.get("offset", 0.0),
        "nodata": rb.get("nodata"),
    }


class EarthSearchSentinel2:
    name = "earth-search"
    collection = "sentinel-2-l2a"
    sensors = ("sentinel-2",)

    def search(self, geom_4326, start, end, max_cloud=None, limit=100):
        body = {
            "collections": [self.collection],
            "intersects": geom_4326,
            "datetime": f"{start.astimezone(UTC).isoformat().replace('+00:00', 'Z')}/"
            f"{end.astimezone(UTC).isoformat().replace('+00:00', 'Z')}",
            "limit": min(limit, 100),
            "sortby": [{"field": "properties.datetime", "direction": "asc"}],
        }
        if max_cloud is not None:
            body["query"] = {"eo:cloud_cover": {"lte": max_cloud}}
        out = []
        for f in _stac_search(get_settings().earth_search_url, body, limit):
            a = f["assets"]
            try:
                assets = {b: _rb(a[k]) for b, k in S2_ASSET_FOR_BAND.items()}
                assets["SCL"] = _rb(a["scl"])
            except KeyError:
                continue  # incomplete item: skip rather than guess
            if f["properties"].get("earthsearch:boa_offset_applied"):
                # Earth Search has already shifted the DNs of baseline >= 04.00 items so that DN * scale is BOA
                # reflectance, but raster:bands still advertises offset -0.1. Applying it again pushed dark and
                # bright-red pixels negative (12-28 % of clear desert pixels; NDVI outside [-1, 1]).
                for b in S2_ASSET_FOR_BAND:
                    assets[b]["offset"] = 0.0
            if "visual" in a:
                assets["visual"] = {"href": a["visual"]["href"]}
            p = f["properties"]
            out.append(
                SceneRef(
                    self.name,
                    self.collection,
                    f["id"],
                    _parse_dt(p["datetime"]),
                    "sentinel-2",
                    p.get("platform"),
                    "L2A",
                    p.get("eo:cloud_cover"),
                    f["geometry"],
                    assets,
                    _props(p),
                )
            )
        return out

    def materialise(self, scene: SceneRef, grid: Grid) -> Materialised:
        bands = list(S2_ASSET_FOR_BAND)

        def read(b):
            a = scene.assets[b]
            arr, valid = read_to_grid(
                "/vsicurl/" + a["href"], grid, resampling=Resampling.bilinear, src_nodata=a.get("nodata"), remote=True
            )
            # Harmonise processing baselines: reflectance = DN*scale + offset (offset -0.1 from baseline 04.00)
            return arr[0] * float(a.get("scale") or 1e-4) + float(a.get("offset") or 0.0), valid

        try:
            with ThreadPoolExecutor(max_workers=6) as ex:
                res = list(ex.map(read, bands))
            scl, scl_valid = read_to_grid(
                "/vsicurl/" + scene.assets["SCL"]["href"],
                grid,
                resampling=Resampling.nearest,
                src_nodata=0,
                remote=True,
            )
        except Exception as e:  # noqa: BLE001 - GDAL raises generic errors for network/COG issues
            raise ProviderUnavailable(f"failed to read {scene.item_id}: {str(e)[:200]}") from None
        data = np.stack([r[0] for r in res]).astype(np.float32)
        valid = np.all([r[1] for r in res], axis=0) & scl_valid
        masks = masks_from_scl(np.where(scl_valid, scl[0], 0))
        masks["nodata"] |= ~valid
        offsets = [float(scene.assets[b].get("offset") or 0.0) for b in bands]
        clear = valid & ~masks["cloud"] & ~masks["shadow"] & ~masks["snow"]
        notes = []
        if offset_already_in_data(data, bands, clear, offsets):
            data -= np.asarray(offsets, np.float32)[:, None, None]
            notes.append(
                "BOA offset not applied: the item metadata asks for it, but applying it made "
                f">{NEG_SHARE_LIMIT:.0%} of clear visible-band pixels negative, so the data is already harmonised"
            )
            log.warning("%s: BOA offset already present in data; not applied again", scene.item_id)
        data[:, ~valid] = np.nan
        return Materialised(
            data,
            bands,
            masks,
            "sentinel2-scl",
            "reflectance",
            [scene.assets[b]["href"] for b in bands] + [scene.assets["SCL"]["href"]],
            notes,
        )


class _PCToken:
    """Anonymous Planetary Computer SAS tokens, cached per collection until shortly before expiry."""

    _cache: dict[str, tuple[str, float]] = {}
    _lock = threading.Lock()

    @classmethod
    def get(cls, collection: str) -> str:
        with cls._lock:
            tok, exp = cls._cache.get(collection, ("", 0.0))
            if tok and time.time() < exp - 300:
                return tok
            try:
                r = httpx.get(
                    f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}", timeout=30, headers=UA
                )
                r.raise_for_status()
                js = r.json()
            except httpx.HTTPError as e:
                raise ProviderUnavailable(f"Planetary Computer token request failed: {e}") from None
            exp_ts = _parse_dt(js["msft:expiry"]).timestamp() if "msft:expiry" in js else time.time() + 1800
            cls._cache[collection] = (js["token"], exp_ts)
            return js["token"]


class PlanetaryComputerSentinel1RTC:
    """Sentinel-1 IW GRD, radiometrically terrain corrected (gamma0, linear power) - converted to dB."""

    name = "planetary-computer"
    collection = "sentinel-1-rtc"
    sensors = ("sentinel-1",)

    def search(self, geom_4326, start, end, max_cloud=None, limit=100):
        body = {
            "collections": [self.collection],
            "intersects": geom_4326,
            "datetime": f"{start.astimezone(UTC).isoformat().replace('+00:00', 'Z')}/"
            f"{end.astimezone(UTC).isoformat().replace('+00:00', 'Z')}",
            "limit": min(limit, 100),
            "sortby": [{"field": "properties.datetime", "direction": "asc"}],
        }
        out = []
        for f in _stac_search(get_settings().planetary_computer_url, body, limit):
            a = f["assets"]
            if "vv" not in a:
                continue
            assets = {"VV": _rb(a["vv"])}
            if "vh" in a:
                assets["VH"] = _rb(a["vh"])
            p = f["properties"]
            out.append(
                SceneRef(
                    self.name,
                    self.collection,
                    f["id"],
                    _parse_dt(p["datetime"]),
                    "sentinel-1",
                    p.get("platform"),
                    "GRD-RTC",
                    None,
                    f["geometry"],
                    assets,
                    _props(p),
                )
            )
        return out

    def materialise(self, scene: SceneRef, grid: Grid) -> Materialised:
        tok = _PCToken.get(self.collection)
        bands, arrs, valids, hrefs = [], [], [], []
        try:
            for b in ("VV", "VH"):
                if b not in scene.assets:
                    continue
                a = scene.assets[b]
                arr, valid = read_to_grid(
                    f"/vsicurl/{a['href']}?{tok}",
                    grid,
                    resampling=Resampling.average,
                    src_nodata=a.get("nodata", -32768),
                    remote=True,
                )
                lin = np.where(valid & (arr[0] > 0), arr[0], np.nan)
                arrs.append(10 * np.log10(lin))
                valids.append(np.isfinite(lin))
                bands.append(b)
                hrefs.append(a["href"])
        except Exception as e:  # noqa: BLE001
            raise ProviderUnavailable(f"failed to read {scene.item_id}: {str(e)[:200]}") from None
        valid = np.all(valids, axis=0)
        data = np.stack(arrs).astype(np.float32)
        data[:, ~valid] = np.nan
        z = np.zeros_like(valid)
        return Materialised(
            data,
            bands,
            {"nodata": ~valid, "cloud": z, "shadow": z, "snow": z, "water": z},
            "sar-nodata-only",
            "gamma0_db",
            hrefs,
        )


class PlanetaryComputerLandsat:
    """Landsat 8/9 Collection 2 Level-2 surface reflectance; QA_PIXEL cloud/shadow masks. Mapped onto the
    Sentinel-2 band names it shares (B02,B03,B04,B08,B11,B12). No red-edge bands."""

    name = "planetary-computer"
    collection = "landsat-c2-l2"
    sensors = ("landsat",)
    BANDS = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir08", "B11": "swir16", "B12": "swir22"}

    def search(self, geom_4326, start, end, max_cloud=None, limit=100):
        body = {
            "collections": [self.collection],
            "intersects": geom_4326,
            "datetime": f"{start.astimezone(UTC).isoformat().replace('+00:00', 'Z')}/"
            f"{end.astimezone(UTC).isoformat().replace('+00:00', 'Z')}",
            "limit": min(limit, 100),
            "query": {"platform": {"in": ["landsat-8", "landsat-9"]}},
            "sortby": [{"field": "properties.datetime", "direction": "asc"}],
        }
        if max_cloud is not None:
            body["query"]["eo:cloud_cover"] = {"lte": max_cloud}
        out = []
        for f in _stac_search(get_settings().planetary_computer_url, body, limit):
            a = f["assets"]
            try:
                assets = {b: _rb(a[k]) for b, k in self.BANDS.items()}
                assets["QA"] = _rb(a["qa_pixel"])
            except KeyError:
                continue
            p = f["properties"]
            out.append(
                SceneRef(
                    self.name,
                    self.collection,
                    f["id"],
                    _parse_dt(p["datetime"]),
                    "landsat",
                    p.get("platform"),
                    "C2L2",
                    p.get("eo:cloud_cover"),
                    f["geometry"],
                    assets,
                    _props(p),
                )
            )
        return out

    def materialise(self, scene: SceneRef, grid: Grid) -> Materialised:
        tok = _PCToken.get(self.collection)
        try:
            arrs, valids = [], []
            for b in self.BANDS:
                a = scene.assets[b]
                arr, valid = read_to_grid(
                    f"/vsicurl/{a['href']}?{tok}", grid, src_nodata=a.get("nodata", 0), remote=True
                )
                arrs.append(arr[0] * float(a.get("scale") or 2.75e-5) + float(a.get("offset") or -0.2))
                valids.append(valid)
            qa, qv = read_to_grid(
                f"/vsicurl/{scene.assets['QA']['href']}?{tok}",
                grid,
                resampling=Resampling.nearest,
                src_nodata=1,
                remote=True,
            )
        except Exception as e:  # noqa: BLE001
            raise ProviderUnavailable(f"failed to read {scene.item_id}: {str(e)[:200]}") from None
        q = np.nan_to_num(qa[0], nan=1).astype(np.uint16)
        valid = np.all(valids, axis=0) & qv & ((q & 1) == 0)
        masks = {
            "nodata": ~valid,
            "cloud": ((q >> 3) & 1).astype(bool) | ((q >> 2) & 1).astype(bool) | ((q >> 1) & 1).astype(bool),
            "shadow": ((q >> 4) & 1).astype(bool),
            "snow": ((q >> 5) & 1).astype(bool),
            "water": ((q >> 7) & 1).astype(bool),
        }
        data = np.stack(arrs).astype(np.float32)
        data[:, ~valid] = np.nan
        return Materialised(
            data,
            list(self.BANDS),
            masks,
            "landsat-qa_pixel",
            "reflectance",
            [scene.assets[b]["href"] for b in self.BANDS],
        )


class EarthSearchCopDEM:
    name = "earth-search"
    collection = "cop-dem-glo-30"
    sensors = ("dem",)

    def search(self, geom_4326, start=None, end=None, max_cloud=None, limit=20):
        body = {"collections": [self.collection], "intersects": geom_4326, "limit": limit}
        out = []
        for f in _stac_search(get_settings().earth_search_url, body, limit):
            out.append(
                SceneRef(
                    self.name,
                    self.collection,
                    f["id"],
                    _parse_dt(f["properties"].get("datetime") or "2021-04-22T00:00:00Z"),
                    "dem",
                    None,
                    "GLO-30",
                    None,
                    f["geometry"],
                    {"DEM": _rb(f["assets"]["data"])},
                    {},
                )
            )
        return out

    def materialise_many(self, scenes: list[SceneRef], grid: Grid) -> Materialised:
        out = np.full((grid.height, grid.width), np.nan, np.float32)
        for s in scenes:
            arr, valid = read_to_grid("/vsicurl/" + s.assets["DEM"]["href"], grid, remote=True)
            out = np.where(np.isnan(out) & valid, arr[0], out)
        valid = np.isfinite(out)
        z = np.zeros_like(valid)
        return Materialised(
            out[None],
            ["DEM"],
            {"nodata": ~valid, "cloud": z, "shadow": z, "snow": z, "water": z},
            "none",
            "metres",
            [s.assets["DEM"]["href"] for s in scenes],
        )

    def materialise(self, scene: SceneRef, grid: Grid) -> Materialised:
        return self.materialise_many([scene], grid)
