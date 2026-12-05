from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import mapping
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ...db.models import Area, ChangeObservation, ImageryAsset, Project, ReviewStatus
from ...db.session import get_db
from ...geo.grid import geodesic_area_km2, utm_epsg_for, validate_polygon_geojson
from ...security.audit import audit
from ..deps import OrgContext, client_ip, get_owned, require
from ..schemas import AreaIn, AreaOut, ProjectIn, ProjectOut

router = APIRouter(prefix="/api/projects", tags=["projects"])


def area_out(a: Area) -> AreaOut:
    return AreaOut(
        id=a.id,
        project_id=a.project_id,
        name=a.name,
        geometry=mapping(to_shape(a.geom)),
        area_km2=a.area_km2,
        utm_epsg=a.utm_epsg,
        created_at=a.created_at,
    )


@router.get("", response_model=list[ProjectOut])
def list_projects(ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    return (
        db.execute(select(Project).where(Project.org_id == ctx.org_id).order_by(Project.created_at.desc()))
        .scalars()
        .all()
    )


@router.post("", response_model=ProjectOut, status_code=201)
def create_project(
    body: ProjectIn, request: Request, ctx: OrgContext = Depends(require("analyse")), db: Session = Depends(get_db)
):
    p = Project(
        org_id=ctx.org_id, name=body.name, description=body.description, domain=body.domain, created_by=ctx.user.id
    )
    db.add(p)
    db.flush()
    audit(
        db,
        "project.create",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="project",
        resource_id=str(p.id),
        ip=client_ip(request),
    )
    db.commit()
    return p


@router.get("/{project_id}")
def get_project(project_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    p = get_owned(db, Project, project_id, ctx)
    areas = db.execute(select(Area).where(Area.project_id == p.id).order_by(Area.created_at)).scalars().all()
    n_obs = db.execute(
        select(func.count()).select_from(ChangeObservation).where(ChangeObservation.project_id == p.id)
    ).scalar()
    n_pending = db.execute(
        select(func.count())
        .select_from(ChangeObservation)
        .where(ChangeObservation.project_id == p.id, ChangeObservation.review_status == ReviewStatus.pending)
    ).scalar()
    return {
        "project": ProjectOut.model_validate(p).model_dump(mode="json"),
        "areas": [area_out(a).model_dump(mode="json") for a in areas],
        "observation_count": n_obs,
        "pending_review": n_pending,
    }


@router.delete("/{project_id}", status_code=204)
def delete_project(
    project_id: uuid.UUID, request: Request, ctx: OrgContext = Depends(require("admin")), db: Session = Depends(get_db)
):
    p = get_owned(db, Project, project_id, ctx)
    audit(
        db,
        "project.delete",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="project",
        resource_id=str(p.id),
        details={"name": p.name},
        ip=client_ip(request),
    )
    db.delete(p)
    db.commit()


@router.post("/{project_id}/areas", response_model=AreaOut, status_code=201)
def create_area(
    project_id: uuid.UUID,
    body: AreaIn,
    request: Request,
    ctx: OrgContext = Depends(require("analyse")),
    db: Session = Depends(get_db),
):
    p = get_owned(db, Project, project_id, ctx)
    try:
        g = validate_polygon_geojson(body.geometry)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    c = g.centroid
    a = Area(
        org_id=ctx.org_id,
        project_id=p.id,
        name=body.name,
        geom=from_shape(g, srid=4326),
        area_km2=round(geodesic_area_km2(g), 4),
        utm_epsg=utm_epsg_for(c.x, c.y),
    )
    db.add(a)
    db.flush()
    audit(
        db,
        "area.create",
        org_id=ctx.org_id,
        user_id=ctx.user.id,
        resource_type="area",
        resource_id=str(a.id),
        ip=client_ip(request),
    )
    db.commit()
    return area_out(a)


@router.get("/{project_id}/areas", response_model=list[AreaOut])
def list_areas(project_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    p = get_owned(db, Project, project_id, ctx)
    return [area_out(a) for a in db.execute(select(Area).where(Area.project_id == p.id)).scalars()]


areas_router = APIRouter(prefix="/api/areas", tags=["areas"])


@areas_router.get("/{area_id}")
def get_area(area_id: uuid.UUID, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)):
    a = get_owned(db, Area, area_id, ctx)
    n_assets = db.execute(select(func.count()).select_from(ImageryAsset).where(ImageryAsset.area_id == a.id)).scalar()
    return {**area_out(a).model_dump(mode="json"), "asset_count": n_assets}


@areas_router.get("/search/intersecting")
def areas_intersecting(
    lon: float, lat: float, ctx: OrgContext = Depends(require("read")), db: Session = Depends(get_db)
):
    """Spatial query (PostGIS ST_Intersects, GiST-indexed): which of my areas contain this point?"""
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise HTTPException(422, "lon/lat out of range")
    pt = func.ST_SetSRID(func.ST_MakePoint(lon, lat), 4326)
    rows = db.execute(select(Area).where(Area.org_id == ctx.org_id, func.ST_Intersects(Area.geom, pt))).scalars().all()
    return [area_out(a).model_dump(mode="json") for a in rows]
