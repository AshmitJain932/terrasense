"""Ingestion: provider scenes and uploads -> analysis-grid GeoTIFFs in object storage + DB metadata +
Temporal Earth Memory samples.

Stored raster layout (one GeoTIFF per asset, on the Area's UTM grid):
  bands 1..N : sensor bands (reflectance 0-1 for optical, gamma0 dB for SAR), float32, NaN = nodata
  last band  : QA bit field (float-encoded uint8) bit0 nodata, bit1 cloud, bit2 shadow, bit3 snow, bit4 water
"""

from __future__ import annotations

import logging
import pathlib
import tempfile
import uuid
from datetime import UTC, datetime

import numpy as np
from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import shape
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Area, ImageryAsset, TemporalSample
from ..geo.grid import Grid, area_mask, grid_for_area
from ..geo.quality import heuristic_cloud_shadow, quality_summary, spectral_indices
from ..geo.raster import inspect_raster, read_grid_tiff, read_to_grid, write_grid_tiff
from ..providers.base import Materialised, SceneRef
from ..providers.registry import get_provider
from ..storage import get_storage


class DuplicateAssetError(ValueError):
    """The resampled content is byte-identical to an asset already stored for this area."""

    def __init__(self, existing_id):
        super().__init__(f"identical imagery content already stored for this area as asset {existing_id}")
        self.existing_id = existing_id


log = logging.getLogger(__name__)
QA_BITS = {"nodata": 0, "cloud": 1, "shadow": 2, "snow": 3, "water": 4}
GRID_RES = 10.0
GRID_PAD_M = 200.0


def area_grid(area: Area) -> Grid:
    return grid_for_area(to_shape(area.geom), area.utm_epsg, GRID_RES, GRID_PAD_M)


def encode_qa(masks: dict[str, np.ndarray]) -> np.ndarray:
    qa = np.zeros(next(iter(masks.values())).shape, np.uint8)
    for k, bit in QA_BITS.items():
        if k in masks:
            qa |= masks[k].astype(np.uint8) << bit
    return qa


def decode_qa(qa: np.ndarray) -> dict[str, np.ndarray]:
    q = np.nan_to_num(qa, nan=1).astype(np.uint8)
    return {k: ((q >> bit) & 1).astype(bool) for k, bit in QA_BITS.items()}


def load_asset(asset: ImageryAsset) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], Grid]:
    """Return ({band: array}, masks, grid) for a stored asset."""
    data, grid, names = read_grid_tiff(get_storage().path_for(asset.storage_uri))
    bands = {n: data[i] for i, n in enumerate(names[:-1])}
    masks = decode_qa(data[-1])
    masks["_method"] = asset.quality.get("mask_method", "unknown")  # type: ignore[assignment]
    return bands, masks, grid


def _index_stats(m: Materialised, clear: np.ndarray) -> dict:
    if m.units != "reflectance" or clear.sum() < 10:
        if m.units == "gamma0_db" and clear.sum() >= 10:
            return {f"{b}_db_median": float(np.nanmedian(m.data[i][clear])) for i, b in enumerate(m.band_names)}
        return {}
    img = {b: m.data[i] for i, b in enumerate(m.band_names)}
    if not all(k in img for k in ("B02", "B03", "B04", "B08", "B11")):
        return {}
    idx = spectral_indices(img)
    out = {}
    for k, v in idx.items():
        vals = v[clear & np.isfinite(v)]
        if vals.size:
            out[f"{k}_mean"] = float(vals.mean())
            out[f"{k}_p10"], out[f"{k}_p50"], out[f"{k}_p90"] = (float(x) for x in np.percentile(vals, [10, 50, 90]))
    return out


def store_materialised(
    db: Session,
    area: Area,
    m: Materialised,
    grid: Grid,
    *,
    provider: str,
    collection: str,
    external_id: str | None,
    sensor: str,
    platform: str | None,
    processing_level: str | None,
    acquired_at: datetime | None,
    cloud_cover: float | None,
    meta: dict,
    user_id=None,
    source_href: str | None = None,
) -> ImageryAsset:
    aoi = area_mask(grid, to_shape(area.geom))
    q = quality_summary(m.masks, aoi, m.mask_method)
    q["units"] = m.units
    q["source_hrefs"] = m.source_hrefs[:20]
    if m.notes:
        q["radiometry_notes"] = m.notes
    qa = encode_qa(m.masks).astype(np.float32)
    stack = np.concatenate([m.data.astype(np.float32), qa[None]], 0)
    st = get_storage()
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td) / "asset.tif"
        write_grid_tiff(
            tmp,
            stack,
            grid,
            m.band_names + ["QA"],
            tags={"provider": provider, "external_id": external_id or "", "units": m.units},
        )
        uri, sha, size = st.put_file(tmp, st.new_key(area.org_id, "assets", ".tif"), move=True)
    dup = db.execute(
        select(ImageryAsset).where(
            ImageryAsset.org_id == area.org_id, ImageryAsset.area_id == area.id, ImageryAsset.sha256 == sha
        )
    ).scalar()
    if dup is not None:
        st.delete(uri)
        raise DuplicateAssetError(dup.id)
    footprint = grid.polygon()
    from ..geo.grid import to_crs

    asset = ImageryAsset(
        org_id=area.org_id,
        project_id=area.project_id,
        area_id=area.id,
        provider=provider,
        collection=collection,
        external_id=external_id,
        source_href=source_href,
        sensor=sensor,
        platform=platform,
        processing_level=processing_level,
        acquired_at=acquired_at,
        footprint=from_shape(to_crs(footprint, grid.crs, 4326), srid=4326),
        crs=grid.crs,
        width=grid.width,
        height=grid.height,
        transform=list(grid.transform)[:6],
        resolution_m=grid.res,
        band_names=m.band_names,
        dtype="float32",
        nodata=None,
        cloud_cover=cloud_cover,
        valid_fraction=q["valid_fraction"],
        clear_fraction=q["clear_fraction"],
        storage_uri=uri,
        sha256=sha,
        size_bytes=size,
        meta=meta,
        quality=q,
        ingested_by=user_id,
    )
    db.add(asset)
    db.flush()
    clear = aoi & ~(m.masks["nodata"] | m.masks["cloud"] | m.masks["shadow"])
    if acquired_at is not None:
        db.add(
            TemporalSample(
                org_id=area.org_id,
                area_id=area.id,
                asset_id=asset.id,
                acquired_at=acquired_at,
                sensor=sensor,
                valid_fraction=q["valid_fraction"],
                clear_fraction=q["clear_fraction"],
                stats=_index_stats(m, clear),
                usable=q["clear_fraction"] >= 0.2,
            )
        )
    return asset


def ingest_scene(db: Session, area: Area, scene: SceneRef, user_id=None) -> tuple[ImageryAsset, bool]:
    """Ingest one provider scene for an area. Idempotent: returns (asset, created)."""
    existing = db.execute(
        select(ImageryAsset).where(
            ImageryAsset.area_id == area.id,
            ImageryAsset.external_id == scene.item_id,
            ImageryAsset.collection == scene.collection,
        )
    ).scalar()
    if existing:
        return existing, False
    grid = area_grid(area)
    prov = get_provider(scene.collection)
    m = prov.materialise(scene, grid)
    meta = {
        "stac": scene.properties,
        "item_id": scene.item_id,
        "provider_cloud_cover": scene.cloud_cover,
        "attribution": "Contains modified Copernicus Sentinel data"
        if scene.sensor.startswith("sentinel")
        else "Landsat courtesy of the U.S. Geological Survey",
    }
    asset = store_materialised(
        db,
        area,
        m,
        grid,
        provider=scene.provider,
        collection=scene.collection,
        external_id=scene.item_id,
        sensor=scene.sensor,
        platform=scene.platform,
        processing_level=scene.processing_level,
        acquired_at=scene.acquired_at,
        cloud_cover=scene.cloud_cover,
        meta=meta,
        user_id=user_id,
        source_href=m.source_hrefs[0] if m.source_hrefs else None,
    )
    return asset, True


def ingest_upload(
    db: Session,
    area: Area,
    path: pathlib.Path,
    *,
    band_names: list[str],
    sensor: str,
    acquired_at: datetime,
    scale: float,
    offset: float,
    max_pixels: int,
    user_id=None,
    original_filename: str = "",
) -> ImageryAsset:
    """Validate an uploaded GeoTIFF, resample it onto the area grid and store it.

    The upload must overlap the area. Cloud masks are computed with the documented heuristic (no provider mask).
    """
    info = inspect_raster(path, max_pixels=max_pixels, untrusted=True)
    if len(band_names) != info.count:
        raise ValueError(f"band_names has {len(band_names)} entries but the raster has {info.count} bands")
    fp = shape(info.footprint_4326)
    if not fp.intersects(to_shape(area.geom)):
        raise ValueError("uploaded raster does not overlap the selected area")
    grid = area_grid(area)
    data, valid = read_to_grid(str(path), grid, src_nodata=info.nodata)
    if valid.sum() == 0:
        raise ValueError("uploaded raster has no valid pixels inside the area")
    if sensor != "sentinel-1":
        data = data * scale + offset
    img = {b: data[i] for i, b in enumerate(band_names)}
    if sensor in ("sentinel-2", "landsat") and all(k in img for k in ("B02", "B03", "B04", "B08", "B11")):
        masks = heuristic_cloud_shadow(img)
        method = "heuristic"
    else:
        z = np.zeros(valid.shape, bool)
        masks = {"cloud": z, "shadow": z, "snow": z, "water": z}
        method = "none"
    masks["nodata"] = ~valid | masks.get("nodata", np.zeros_like(valid))
    m = Materialised(data, band_names, masks, method, "gamma0_db" if sensor == "sentinel-1" else "reflectance", [])
    meta = {
        "upload": {
            "filename": "".join(c for c in original_filename if c.isalnum() or c in "._- ")[:200],
            "source_crs": info.crs,
            "source_size": [info.width, info.height],
            "source_resolution_m": info.resolution_m,
            "tags": info.tags,
            "warnings": info.warnings,
            "scale": scale,
            "offset": offset,
        }
    }
    return store_materialised(
        db,
        area,
        m,
        grid,
        provider="upload",
        collection="upload",
        external_id=None,
        sensor=sensor,
        platform=None,
        processing_level="user",
        acquired_at=acquired_at,
        cloud_cover=None,
        meta=meta,
        user_id=user_id,
    )


def build_temporal_memory(
    db: Session,
    area: Area,
    collection: str,
    start: datetime,
    end: datetime,
    max_cloud: float,
    max_scenes: int,
    progress=None,
    user_id=None,
) -> dict:
    """Search and ingest a time series for an area (skipping scenes already ingested). Continues past
    individual scene failures and reports them; previously ingested data is never removed."""
    prov = get_provider(collection)
    from shapely.geometry import mapping

    aoi = to_shape(area.geom)
    # Adjacent tiles / orbit segments of the same pass return several items per day: search wide, then keep one
    # scene per date - the one whose footprint covers most of the area, then the lowest provider cloud cover.
    scenes = prov.search(mapping(aoi), start, end, max_cloud=max_cloud, limit=min(3 * max_scenes, 500))

    def rank(sc):
        try:
            cov = shape(sc.footprint).intersection(aoi).area / max(aoi.area, 1e-12)
        except Exception:  # noqa: BLE001 - malformed footprint: rank last
            cov = 0.0
        return (round(cov, 3), -(sc.cloud_cover if sc.cloud_cover is not None else 100))

    by_day: dict = {}
    for s in scenes:
        k = s.acquired_at.date()
        if k not in by_day or rank(s) > rank(by_day[k]):
            by_day[k] = s
    scenes = sorted(by_day.values(), key=lambda s: s.acquired_at)[:max_scenes]
    created, skipped, failed = 0, 0, []
    for i, s in enumerate(scenes):
        try:
            _, c = ingest_scene(db, area, s, user_id)
            db.commit()
            created += c
            skipped += not c
        except Exception as e:  # noqa: BLE001 - one bad scene must not abort the series
            db.rollback()
            failed.append({"item_id": s.item_id, "error": str(e)[:300]})
            log.warning("temporal ingest failed for %s: %s", s.item_id, e)
        if progress:
            progress((i + 1) / max(len(scenes), 1), f"{i + 1}/{len(scenes)} scenes")
    return {"found": len(scenes), "ingested": created, "already_present": skipped, "failed": failed}


def now_utc() -> datetime:
    return datetime.now(UTC)


def new_ref() -> str:
    return "OBS-" + uuid.uuid4().hex[:8].upper()
