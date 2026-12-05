from __future__ import annotations

import pathlib
import tempfile
import uuid
from datetime import datetime

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from geoalchemy2.shape import to_shape
from shapely.geometry import mapping
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...config import get_settings
from ...db.models import Area, ImageryAsset, ProcessingJob, TemporalSample
from ...db.session import get_db
from ...geo.raster import RasterValidationError
from ...geo.render import sar_png, true_colour_png
from ...pipeline.ingest import DuplicateAssetError, area_grid, ingest_upload, load_asset
from ...providers.base import ProviderUnavailable, SceneRef
from ...providers.registry import get_provider
from ...security.audit import audit
from ..deps import OrgContext, client_ip, get_owned, require
from ..schemas import AssetOut, IngestIn, JobOut, SceneSearchIn, TemporalBuildIn

router = APIRouter(prefix="/api", tags=["imagery"])
UPLOAD_SENSORS = {"sentinel-2", "landsat", "sentinel-1", "other"}
VALID_BAND = set("B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B10 B11 B12 VV VH RED GREEN BLUE NIR".split())


ALLOWED_ASSET_HOSTS = frozenset(
    {
        "sentinel-cogs.s3.us-west-2.amazonaws.com",  # Earth Search Sentinel-2 L2A COGs
        "sentinel1euwestrtc.blob.core.windows.net",  # Planetary Computer Sentinel-1 RTC
        "landsateuwest.blob.core.windows.net",  # Planetary Computer Landsat C2 L2
    }
)


def validate_scene_ref(sc: dict, collection: str) -> dict:
    """Strictly validate a client-echoed scene ref. Fails closed: every asset must be an https URL on a known
    provider host (no userinfo, no port), so the worker can never be pointed at arbitrary URLs (SSRF)."""
    from urllib.parse import urlsplit

    try:
        ref = SceneRef.from_json(sc)
    except (KeyError, TypeError, ValueError):
        raise HTTPException(422, "malformed scene ref") from None
    if ref.collection != collection:
        raise HTTPException(422, "scene ref collection does not match the request")
    if not isinstance(ref.assets, dict) or not ref.assets or len(ref.assets) > 40:
        raise HTTPException(422, "scene ref has no assets")
    for name, a in ref.assets.items():
        if not isinstance(a, dict) or not isinstance(a.get("href"), str):
            raise HTTPException(422, f"scene asset {str(name)[:20]!r} is malformed")
        u = urlsplit(a["href"])
        if u.scheme != "https" or u.hostname not in ALLOWED_ASSET_HOSTS or u.port or u.username or u.password:
            raise HTTPException(422, "scene asset href is not on an allowed provider host")
    return ref.to_json()


def enqueue(db: Session, ctx: OrgContext, kind: str, params: dict, project_id=None) -> ProcessingJob:
    j = ProcessingJob(org_id=ctx.org_id, project_id=project_id, kind=kind, params=params, created_by=ctx.user.id)
    db.add(j)
    db.flush()
    return j


@router.post("/areas/{area_id}/scenes/search")
def search_scenes(
    area_id: uuid.UUID, body: SceneSearchIn, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)
):
    area = get_owned(db, Area, area_id, ctx)
    try:
        scenes = get_provider(body.collection).search(
            mapping(to_shape(area.geom)), body.start, body.end, max_cloud=body.max_cloud, limit=body.limit
        )
    except ProviderUnavailable as e:
        raise HTTPException(503, f"provider unavailable: {e}. Previously ingested imagery remains usable.") from None
    have = set(db.execute(select(ImageryAsset.external_id).where(ImageryAsset.area_id == area.id)).scalars())
    return [{**s.to_json(), "already_ingested": s.item_id in have} for s in scenes]


@router.post("/areas/{area_id}/ingest", response_model=JobOut, status_code=202)
def ingest(
    area_id: uuid.UUID,
    body: IngestIn,
    request: Request,
    ctx: OrgContext = Depends(require("analyse")),
    db: Session = Depends(get_db),
):
    area = get_owned(db, Area, area_id, ctx)
    params = {"area_id": str(area.id), "collection": body.collection, "item_ids": body.item_ids}
    if body.scenes:
        params["scenes"] = [
            validate_scene_ref(sc, body.collection)
            for sc in body.scenes
            if isinstance(sc, dict) and sc.get("item_id") in set(body.item_ids)
        ]
    if not params.get("scenes"):
        raise HTTPException(422, "pass the scene refs returned by /scenes/search")
    j = enqueue(db, ctx, "ingest", params, area.project_id)
    audit(
        db,
        "imagery.ingest_requested",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="job",
        resource_id=str(j.id),
        details={"items": body.item_ids[:20]},
        ip=client_ip(request),
    )
    db.commit()
    return j


@router.post("/areas/{area_id}/temporal-memory", response_model=JobOut, status_code=202)
def build_memory(
    area_id: uuid.UUID,
    body: TemporalBuildIn,
    request: Request,
    ctx: OrgContext = Depends(require("analyse")),
    db: Session = Depends(get_db),
):
    area = get_owned(db, Area, area_id, ctx)
    if body.end <= body.start:
        raise HTTPException(422, "end must be after start")
    j = enqueue(
        db,
        ctx,
        "temporal_memory",
        {
            "area_id": str(area.id),
            "collection": body.collection,
            "start": body.start.isoformat(),
            "end": body.end.isoformat(),
            "max_cloud": body.max_cloud,
            "max_scenes": body.max_scenes,
        },
        area.project_id,
    )
    audit(
        db,
        "temporal.build_requested",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="job",
        resource_id=str(j.id),
        ip=client_ip(request),
    )
    db.commit()
    return j


@router.post("/areas/{area_id}/upload", response_model=AssetOut, status_code=201)
async def upload(
    area_id: uuid.UUID,
    request: Request,
    file: UploadFile = File(...),
    band_names: str = Form(...),
    sensor: str = Form(...),
    acquired_at: datetime = Form(...),
    scale: float = Form(1.0),
    offset: float = Form(0.0),
    ctx: OrgContext = Depends(require("analyse")),
    db: Session = Depends(get_db),
):
    s = get_settings()
    area = get_owned(db, Area, area_id, ctx)
    if sensor not in UPLOAD_SENSORS:
        raise HTTPException(422, f"sensor must be one of {sorted(UPLOAD_SENSORS)}")
    names = [b.strip().upper() for b in band_names.split(",") if b.strip()]
    if not names or len(names) > 32 or any(n not in VALID_BAND for n in names):
        raise HTTPException(422, f"band_names must be a comma-separated list drawn from {sorted(VALID_BAND)}")
    if not (1e-8 <= abs(scale) <= 1e4) or not (-1e4 <= offset <= 1e4):
        raise HTTPException(422, "scale/offset out of range")
    limit = s.max_upload_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as td:
        tmp = (
            pathlib.Path(td) / f"upload-{uuid.uuid4().hex}.tif"
        )  # server-chosen name; client filename never used as a path
        size = 0
        with open(tmp, "wb") as fh:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"upload exceeds {s.max_upload_mb} MB")
                fh.write(chunk)
        try:
            asset = ingest_upload(
                db,
                area,
                tmp,
                band_names=names,
                sensor=sensor,
                acquired_at=acquired_at,
                scale=scale,
                offset=offset,
                max_pixels=s.max_raster_pixels,
                user_id=ctx.user.id,
                original_filename=file.filename or "",
            )
        except DuplicateAssetError as e:
            db.rollback()
            raise HTTPException(409, str(e)) from None
        except (RasterValidationError, ValueError) as e:
            db.rollback()
            raise HTTPException(422, f"invalid raster: {e}") from None
    audit(
        db,
        "imagery.upload",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="asset",
        resource_id=str(asset.id),
        details={"sha256": asset.sha256, "bytes": size},
        ip=client_ip(request),
    )
    db.commit()
    return asset


@router.get("/areas/{area_id}/assets", response_model=list[AssetOut])
def list_assets(
    area_id: uuid.UUID,
    sensor: str | None = None,
    ctx: OrgContext = Depends(require("read")),
    db: Session = Depends(get_db),
):
    area = get_owned(db, Area, area_id, ctx)
    q = select(ImageryAsset).where(ImageryAsset.area_id == area.id)
    if sensor:
        q = q.where(ImageryAsset.sensor == sensor)
    return db.execute(q.order_by(ImageryAsset.acquired_at)).scalars().all()


@router.get("/assets/{asset_id}", response_model=AssetOut)
def get_asset(asset_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    return get_owned(db, ImageryAsset, asset_id, ctx)


@router.get("/assets/{asset_id}/quicklook.png")
def quicklook(asset_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    a = get_owned(db, ImageryAsset, asset_id, ctx)
    bands, masks, _ = load_asset(a)
    valid = ~masks["nodata"]
    if a.sensor == "sentinel-1":
        png = sar_png(bands["VV"], valid)
    elif all(k in bands for k in ("B04", "B03", "B02")):
        png = true_colour_png(bands["B04"], bands["B03"], bands["B02"], valid)
    else:
        b0 = next(iter(bands.values()))
        png = true_colour_png(b0, b0, b0, valid)
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/assets/{asset_id}/bounds")
def asset_bounds(asset_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    a = get_owned(db, ImageryAsset, asset_id, ctx)
    area = db.get(Area, a.area_id)
    return {"coordinates": area_grid(area).corners_lonlat()}


@router.get("/areas/{area_id}/timeline")
def timeline(area_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    """Temporal Earth Memory of an area: every acquisition with measured quality and index statistics."""
    area = get_owned(db, Area, area_id, ctx)
    rows = db.execute(
        select(TemporalSample, ImageryAsset)
        .join(ImageryAsset, ImageryAsset.id == TemporalSample.asset_id)
        .where(TemporalSample.area_id == area.id)
        .order_by(TemporalSample.acquired_at)
    ).all()
    return [
        {
            "asset_id": str(a.id),
            "date": t.acquired_at.isoformat(),
            "sensor": t.sensor,
            "platform": a.platform,
            "valid_fraction": round(t.valid_fraction, 4),
            "clear_fraction": round(t.clear_fraction, 4),
            "usable": t.usable,
            "stats": {
                k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else None) for k, v in t.stats.items()
            },
            "external_id": a.external_id,
        }
        for t, a in rows
    ]


jobs_router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@jobs_router.get("", response_model=list[JobOut])
def list_jobs(limit: int = 50, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    return (
        db.execute(
            select(ProcessingJob)
            .where(ProcessingJob.org_id == ctx.org_id)
            .order_by(ProcessingJob.created_at.desc())
            .limit(min(max(limit, 1), 200))
        )
        .scalars()
        .all()
    )


@jobs_router.get("/{job_id}", response_model=JobOut)
def get_job(job_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    return get_owned(db, ProcessingJob, job_id, ctx)
