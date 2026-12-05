"""Demo mode: seed a working TerraMind Verify workspace from REAL open satellite data (no paid credentials).

    python -m terramind.demo                 # seed (idempotent; re-running reuses what exists)
    python -m terramind.demo --skip-analysis # ingest only

What it does (every step uses the same code paths as the API/worker):
  1. creates the demo organisation and users (admin / analyst / reviewer / viewer). Passwords come from
     TERRAMIND_DEMO_PASSWORD or are generated and printed once - nothing is hard-coded;
  2. project "Navi Mumbai airport works" with an area over the Navi Mumbai International Airport construction site
     (public civilian infrastructure; large, well documented change between 2019 and 2024);
  3. searches Earth Search for Sentinel-2 L2A scenes in a dry-season window of each year, ingests candidates and
     keeps the clearest over the area (measured from the SCL mask, not the scene-level cloud percentage);
  4. builds the area's Temporal Earth Memory (dry-season S2 acquisitions 2023-2025, capped);
  5. finds a Sentinel-1 RTC pair (Planetary Computer) with the same relative orbit and pass direction that
     brackets the optical interval, so cross-sensor evidence can be evaluated;
  6. runs the verification analysis and generates the PDF report.

Nothing here fabricates imagery or results: if a provider is unreachable the step fails loudly and the
script says which data is missing.
"""

from __future__ import annotations

import argparse
import os
import secrets
from datetime import UTC, datetime

from geoalchemy2.shape import from_shape
from shapely.geometry import mapping, shape
from sqlalchemy import select

from .db.models import Analysis, Area, ImageryAsset, JobStatus, Membership, Organisation, Project, Role, User
from .db.session import get_sessionmaker
from .geo.grid import geodesic_area_km2, utm_epsg_for, validate_polygon_geojson
from .pipeline.ingest import build_temporal_memory, ingest_scene
from .pipeline.verify import config_hash, run_analysis
from .providers.registry import get_provider
from .security.passwords import hash_password

DEMO_ORG = "TerraMind Demo"
DEMO_USERS = [
    ("admin@demo.terramind.local", Role.admin),
    ("analyst@demo.terramind.local", Role.analyst),
    ("reviewer@demo.terramind.local", Role.reviewer),
    ("viewer@demo.terramind.local", Role.viewer),
]
SITE = {
    "type": "Polygon",
    "coordinates": [[[73.050, 18.980], [73.080, 18.980], [73.080, 19.005], [73.050, 19.005], [73.050, 18.980]]],
}
BEFORE_WINDOW = (datetime(2019, 1, 1, tzinfo=UTC), datetime(2019, 3, 31, tzinfo=UTC))
AFTER_WINDOW = (datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 3, 31, tzinfo=UTC))


def log(msg: str):
    print(f"[demo] {msg}", flush=True)


def ensure_org(db) -> tuple[Organisation, User, str | None]:
    org = db.execute(select(Organisation).where(Organisation.slug == "terramind-demo")).scalar()
    password = None
    if org is None:
        org = Organisation(name=DEMO_ORG, slug="terramind-demo")
        db.add(org)
        db.flush()
    admin = None
    for email, role in DEMO_USERS:
        u = db.execute(select(User).where(User.email == email)).scalar()
        if u is None:
            if password is None:
                password = os.environ.get("TERRAMIND_DEMO_PASSWORD") or ("Demo-" + secrets.token_urlsafe(12))
            u = User(email=email, full_name=f"Demo {role.value}", password_hash=hash_password(password))
            db.add(u)
            db.flush()
            db.add(Membership(user_id=u.id, org_id=org.id, role=role))
        if role == Role.admin:
            admin = u
    db.commit()
    return org, admin, password


def ensure_area(db, org, user) -> Area:
    p = db.execute(
        select(Project).where(Project.org_id == org.id, Project.name == "Navi Mumbai airport works")
    ).scalar()
    if p is None:
        p = Project(
            org_id=org.id,
            name="Navi Mumbai airport works",
            domain="infrastructure",
            created_by=user.id,
            description="Demo: verifying large-scale civilian construction (airport platform, runway, access "
            "roads) between 2019 and 2024 from open Sentinel-1/2 data.",
        )
        db.add(p)
        db.flush()
    a = db.execute(select(Area).where(Area.project_id == p.id)).scalar()
    if a is None:
        g = validate_polygon_geojson(SITE)
        c = shape(SITE).centroid
        a = Area(
            org_id=org.id,
            project_id=p.id,
            name="Airport platform",
            geom=from_shape(g, srid=4326),
            area_km2=geodesic_area_km2(g),
            utm_epsg=utm_epsg_for(c.x, c.y),
        )
        db.add(a)
    db.commit()
    return a


def clearest_s2(db, area, window, user, n_candidates=4) -> ImageryAsset:
    prov = get_provider("sentinel-2-l2a")
    scenes = prov.search(mapping(shape(SITE)), *window, max_cloud=20, limit=100)
    if not scenes:
        raise SystemExit(f"no Sentinel-2 scenes found for {window[0].date()}..{window[1].date()} - provider reachable?")
    scenes = sorted(scenes, key=lambda s: s.cloud_cover if s.cloud_cover is not None else 100)[:n_candidates]
    assets = []
    for s in scenes:
        a, created = ingest_scene(db, area, s, user.id)
        db.commit()
        log(f"  {'ingested' if created else 'reused  '} {s.item_id}  clear over area = {a.clear_fraction:.2f}")
        assets.append(a)
    best = max(assets, key=lambda a: (round(a.clear_fraction or 0, 2), -(a.cloud_cover or 0)))
    log(f"  -> using {best.external_id} ({best.acquired_at.date()}, clear {best.clear_fraction:.2f})")
    return best


def coincident_water_pair(db, area, user, max_gap_days: float = 2.0):
    """For the water-extent view: a Sentinel-1 scene acquired within ``max_gap_days`` of a clear Sentinel-2 scene
    already in the Temporal Earth Memory (2024/25 season, when S1A and S1C were both in orbit)."""
    opt = (
        db.execute(
            select(ImageryAsset).where(
                ImageryAsset.area_id == area.id,
                ImageryAsset.sensor == "sentinel-2",
                ImageryAsset.acquired_at >= datetime(2024, 11, 1, tzinfo=UTC),
            )
        )
        .scalars()
        .all()
    )
    opt = [o for o in opt if (o.clear_fraction or 0) >= 0.9]
    if not opt:
        log("  no clear 2024/25 Sentinel-2 scene in memory; skipping the water-extent pair")
        return None
    prov = get_provider("sentinel-1-rtc")
    s1 = prov.search(
        mapping(shape(SITE)), datetime(2024, 11, 1, tzinfo=UTC), datetime(2025, 5, 31, tzinfo=UTC), limit=100
    )
    best = None
    for sc in s1:
        for o in opt:
            gap = abs((sc.acquired_at - o.acquired_at).total_seconds()) / 86400
            if gap <= max_gap_days and (best is None or gap < best[0]):
                best = (gap, sc, o)
    if best is None:
        log(f"  no Sentinel-1 scene within {max_gap_days} days of a clear Sentinel-2 scene; skipping")
        return None
    a, _ = ingest_scene(db, area, best[1], user.id)
    db.commit()
    log(f"  water pair: {best[2].external_id} + {best[1].item_id} ({best[0]:.1f} days apart)")
    return best[2], a


def sar_pair(db, area, before: ImageryAsset, after: ImageryAsset, user):
    """S1 RTC scenes with identical relative orbit + pass direction: last before the optical 'before' date and
    first after the optical 'after' date (so the SAR interval brackets the optical one)."""
    prov = get_provider("sentinel-1-rtc")
    g = mapping(shape(SITE))
    pre = prov.search(g, datetime(before.acquired_at.year, 1, 1, tzinfo=UTC), before.acquired_at, limit=100)
    post = prov.search(g, after.acquired_at, datetime(after.acquired_at.year, 6, 30, tzinfo=UTC), limit=100)

    def key(s):
        return (s.properties.get("sat:relative_orbit"), s.properties.get("sat:orbit_state"))

    for s_post in sorted(post, key=lambda s: s.acquired_at):
        match = [s for s in pre if key(s) == key(s_post) and None not in key(s)]
        if match:
            s_pre = max(match, key=lambda s: s.acquired_at)
            a1, _ = ingest_scene(db, area, s_pre, user.id)
            a2, _ = ingest_scene(db, area, s_post, user.id)
            db.commit()
            log(f"  SAR pair: {s_pre.item_id} -> {s_post.item_id} (orbit {key(s_post)})")
            return a1, a2
    log("  no geometry-matched Sentinel-1 pair found; analysis will run without cross-sensor evidence")
    return None, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-analysis", action="store_true")
    ap.add_argument("--skip-memory", action="store_true")
    ap.add_argument("--memory-scenes", type=int, default=40)
    a = ap.parse_args(argv)
    db = get_sessionmaker()()
    org, admin, password = ensure_org(db)
    area = ensure_area(db, org, admin)
    log(f"organisation '{org.name}', area '{area.name}' ({area.area_km2:.2f} km², EPSG:{area.utm_epsg})")
    log("Sentinel-2 'before' candidates (Jan-Mar 2019):")
    before = clearest_s2(db, area, BEFORE_WINDOW, admin)
    log("Sentinel-2 'after' candidates (Jan-Mar 2024):")
    after = clearest_s2(db, area, AFTER_WINDOW, admin)
    if not a.skip_memory:
        log(f"building Temporal Earth Memory (dry seasons 2023-2025, <= {a.memory_scenes} scenes per season)...")
        for y in (2023, 2024, 2025):
            r = build_temporal_memory(
                db,
                area,
                "sentinel-2-l2a",
                datetime(y - 1, 11, 1, tzinfo=UTC),
                datetime(y, 5, 31, tzinfo=UTC),
                40,
                a.memory_scenes,
                user_id=admin.id,
            )
            log(f"  season {y - 1}/{y}: {r}")
        r = build_temporal_memory(
            db,
            area,
            "sentinel-2-l2a",
            datetime(2018, 11, 1, tzinfo=UTC),
            datetime(2019, 5, 31, tzinfo=UTC),
            40,
            a.memory_scenes,
            user_id=admin.id,
        )
        log(f"  baseline season 2018/2019: {r}")
    log("Sentinel-1 RTC pair (Planetary Computer):")
    sb, sa = sar_pair(db, area, before, after, admin)
    log("Near-coincident Sentinel-1/Sentinel-2 pair for the water-extent view:")
    coincident_water_pair(db, area, admin)
    if a.skip_analysis:
        return
    cfg = {"use_temporal_memory": True, "use_weather_context": True, "min_object_pixels": 6}
    an = Analysis(
        org_id=org.id,
        project_id=area.project_id,
        area_id=area.id,
        before_asset_id=before.id,
        after_asset_id=after.id,
        sar_before_asset_id=sb.id if sb else None,
        sar_after_asset_id=sa.id if sa else None,
        config=cfg,
        config_hash=config_hash(cfg),
        created_by=admin.id,
        status=JobStatus.running,
    )
    db.add(an)
    db.commit()
    log("running verification analysis...")
    summary = run_analysis(db, an, progress=lambda f, m="": None)
    an.status = JobStatus.succeeded
    an.finished_at = datetime.now(UTC)
    db.commit()
    log(f"  objects={summary.get('n_objects')} assessments={summary.get('assessment_counts')}")
    from .services.reports import generate_report

    rep = generate_report(db, an.id, admin.id, "Navi Mumbai airport works - verification report (demo)")
    db.commit()
    log(f"  report {rep.id} sha256={rep.sha256[:16]}...")
    print()
    print("Demo ready. Sign in with any of:", ", ".join(e for e, _ in DEMO_USERS))
    if password:
        print("Password (shown once; set TERRAMIND_DEMO_PASSWORD to choose your own):", password)
    else:
        print("Users already existed; their passwords were not changed.")


if __name__ == "__main__":
    main()
