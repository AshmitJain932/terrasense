"""Raster IO, validation, metadata extraction and resampling onto analysis grids.

Security: uploaded files are untrusted. We (1) check magic bytes, (2) open with the GTiff driver only,
(3) disable GDAL network access and sibling-file scanning for local files, (4) bound pixel counts,
(5) sanitise textual metadata to plain, length-limited strings that are stored and never interpreted.
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass, field

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping, shape

from .grid import Grid

TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
SAFE_LOCAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    GDAL_HTTP_MAX_RETRY="0",
    GTIFF_REPORT_COMPD_CS="NO",
)
REMOTE_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.TIF,.TIFF",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="1",
    VSI_CACHE="TRUE",
    GDAL_CACHEMAX=256,
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
)
SUPPORTED_DTYPES = {"uint8", "uint16", "int16", "uint32", "int32", "float32", "float64"}


class RasterValidationError(ValueError):
    pass


@dataclass
class RasterInfo:
    crs: str
    width: int
    height: int
    count: int
    dtype: str
    nodata: float | None
    transform: list[float]
    resolution_m: float
    footprint_4326: dict
    band_descriptions: list[str]
    tags: dict
    warnings: list[str] = field(default_factory=list)


_SAFE_TAG = re.compile(r"[^\w\s.,:;/+\-()=%#@]")


def sanitise_tags(tags: dict, max_items: int = 64, max_len: int = 256) -> dict:
    """Keep metadata as inert data: restricted charset, bounded size. Never evaluated or executed."""
    out = {}
    for i, (k, v) in enumerate(tags.items()):
        if i >= max_items:
            break
        k2 = _SAFE_TAG.sub("", str(k))[:64]
        v2 = _SAFE_TAG.sub("", str(v))[:max_len]
        if k2:
            out[k2] = v2
    return out


def check_magic(path: pathlib.Path) -> None:
    with open(path, "rb") as f:
        head = f.read(4)
    if head not in TIFF_MAGIC:
        raise RasterValidationError("file is not a TIFF/GeoTIFF (magic bytes mismatch)")


def inspect_raster(path: str | pathlib.Path, max_pixels: int = 12_000 * 12_000, untrusted: bool = True) -> RasterInfo:
    path = pathlib.Path(path)
    if untrusted:
        check_magic(path)
    try:
        with rasterio.Env(**SAFE_LOCAL_ENV), rasterio.open(path, driver="GTiff") as ds:
            if ds.crs is None:
                raise RasterValidationError("raster has no coordinate reference system")
            if ds.transform.is_identity:
                raise RasterValidationError("raster has no georeferencing transform")
            if ds.width * ds.height > max_pixels:
                raise RasterValidationError(f"raster too large ({ds.width}x{ds.height}); limit {max_pixels} pixels")
            if ds.width < 2 or ds.height < 2:
                raise RasterValidationError("raster has fewer than 2x2 pixels")
            dt = ds.dtypes[0]
            if dt not in SUPPORTED_DTYPES:
                raise RasterValidationError(f"unsupported dtype {dt}")
            warnings = []
            if abs(ds.transform.b) > 1e-12 or abs(ds.transform.d) > 1e-12:
                warnings.append("rotated geotransform; will be resampled to a north-up grid")
            # Read a decimated overview to make sure the pixel data is actually decodable (catches truncation).
            try:
                ds.read(1, out_shape=(min(ds.height, 64), min(ds.width, 64)))
                ds.read(ds.count, window=((ds.height - 1, ds.height), (ds.width - 1, ds.width)))
            except Exception as e:  # noqa: BLE001
                raise RasterValidationError(f"raster pixel data is corrupt or truncated: {e}") from None
            if ds.crs.is_geographic:
                # approximate metres per degree at the centre latitude
                lat = (ds.bounds.top + ds.bounds.bottom) / 2
                res_m = abs(ds.res[0]) * 111_320 * max(np.cos(np.radians(lat)), 1e-6)
            else:
                res_m = abs(ds.res[0]) * (ds.crs.linear_units_factor[1] if ds.crs.linear_units_factor else 1.0)
            fp = transform_geom(ds.crs, "EPSG:4326", mapping(box(*ds.bounds)))
            g = shape(fp)
            if not g.is_valid or g.is_empty:
                raise RasterValidationError("raster footprint is invalid in EPSG:4326")
            return RasterInfo(
                crs=ds.crs.to_string(),
                width=ds.width,
                height=ds.height,
                count=ds.count,
                dtype=dt,
                nodata=ds.nodata,
                transform=list(ds.transform)[:6],
                resolution_m=float(res_m),
                footprint_4326=fp,
                band_descriptions=[d or f"band{i + 1}" for i, d in enumerate(ds.descriptions)],
                tags=sanitise_tags(ds.tags()),
                warnings=warnings,
            )
    except RasterValidationError:
        raise
    except rasterio.errors.RasterioIOError as e:
        raise RasterValidationError(f"cannot open raster: {str(e)[:200]}") from None


def read_to_grid(
    src: str,
    grid: Grid,
    bands: list[int] | None = None,
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float | None = None,
    remote: bool = False,
    dtype="float32",
) -> tuple[np.ndarray, np.ndarray]:
    """Read (and reproject/resample) a raster onto ``grid`` through a WarpedVRT.

    Works for local files and for remote COGs (``/vsicurl/https://...``), fetching only the needed byte ranges.
    Returns (data[C,H,W] float32 with NaN for nodata, valid_mask[H,W]).
    """
    env = REMOTE_ENV if remote else SAFE_LOCAL_ENV
    with rasterio.Env(**env), rasterio.open(src) as ds:
        nod = src_nodata if src_nodata is not None else ds.nodata
        vrt_opts = dict(
            crs=grid.crs,
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            resampling=resampling,
            dtype=dtype,
        )
        if nod is not None:
            vrt_opts.update(src_nodata=nod, nodata=np.nan)
        else:
            vrt_opts.update(nodata=np.nan)
        with WarpedVRT(ds, **vrt_opts) as vrt:
            idx = bands or list(range(1, ds.count + 1))
            arr = vrt.read(idx, masked=False).astype(np.float32)
            # Areas outside the source footprint come back as nodata (NaN); also respect dataset masks.
            valid = np.isfinite(arr).all(0)
            try:
                m = vrt.read_masks(1) > 0
                valid &= m
            except Exception:  # noqa: BLE001, S110 - per-dataset masks are optional; NaN test above still applies
                pass
    arr[:, ~valid] = np.nan
    return arr, valid


def write_grid_tiff(
    path: pathlib.Path,
    data: np.ndarray,
    grid: Grid,
    band_names: list[str] | None = None,
    nodata: float | None = np.nan,
    tags: dict | None = None,
) -> None:
    if data.ndim == 2:
        data = data[None]
    profile = dict(
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=data.shape[0],
        dtype=data.dtype.name,
        crs=grid.crs,
        transform=grid.transform,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        nodata=nodata,
    )
    if grid.width < 256 or grid.height < 256:
        profile.update(tiled=False)
        profile.pop("blockxsize")
        profile.pop("blockysize")
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(data)
        if band_names:
            for i, n in enumerate(band_names, 1):
                ds.set_band_description(i, n)
        if tags:
            ds.update_tags(**{k: str(v) for k, v in tags.items()})


def read_grid_tiff(path: pathlib.Path) -> tuple[np.ndarray, Grid, list[str]]:
    with rasterio.Env(**SAFE_LOCAL_ENV), rasterio.open(path) as ds:
        g = Grid(ds.crs.to_string(), ds.transform, ds.width, ds.height)
        return ds.read().astype(np.float32), g, [d or f"band{i + 1}" for i, d in enumerate(ds.descriptions)]
