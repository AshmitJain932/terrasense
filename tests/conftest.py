"""Shared fixtures. Tests run against a real PostgreSQL+PostGIS database (TERRAMIND_TEST_DATABASE_URL)."""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
TEST_DB = os.environ.get(
    "TERRAMIND_TEST_DATABASE_URL", "postgresql+psycopg://terramind:terramind_dev@localhost:5432/terramind_test"
)
os.environ["TERRAMIND_DATABASE_URL"] = TEST_DB
os.environ["TERRAMIND_ENV"] = "test"
os.environ.setdefault("TERRAMIND_SECRET_KEY", "test-secret-key-0123456789-abcdefghijklmnop")
os.environ["TERRAMIND_RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ["TERRAMIND_AUTH_RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ.pop("TERRAMIND_ANTHROPIC_API_KEY", None)


@pytest.fixture(scope="session")
def storage_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("storage")
    os.environ["TERRAMIND_STORAGE_DIR"] = str(d)
    return d


@pytest.fixture(scope="session")
def migrated_db(storage_dir):
    """Apply Alembic migrations from scratch to the test database (also tests the migrations)."""
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, text

    eng = create_engine(TEST_DB)
    with eng.begin() as c:
        rows = (
            c.execute(
                text(
                    "SELECT tablename FROM pg_tables WHERE schemaname='public' AND tablename NOT IN ('spatial_ref_sys')"
                )
            )
            .scalars()
            .all()
        )
        for t in rows:
            c.execute(text(f'DROP TABLE IF EXISTS "{t}" CASCADE'))
        for t in ("role", "job_status", "evidence_level", "system_assessment", "review_status"):
            c.execute(text(f"DROP TYPE IF EXISTS {t} CASCADE"))
    cfg = Config(str(ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "backend" / "migrations"))
    command.upgrade(cfg, "head")
    from terramind.config import get_settings

    get_settings.cache_clear()
    yield eng


@pytest.fixture()
def db(migrated_db):
    from sqlalchemy import text

    from terramind.db.session import get_sessionmaker

    with migrated_db.begin() as c:
        tables = (
            c.execute(
                text(
                    "SELECT tablename FROM pg_tables WHERE schemaname='public' AND tablename NOT IN "
                    "('spatial_ref_sys','alembic_version')"
                )
            )
            .scalars()
            .all()
        )
        c.execute(text("TRUNCATE " + ", ".join(f'"{t}"' for t in tables) + " RESTART IDENTITY CASCADE"))
    s = get_sessionmaker()()
    yield s
    s.close()


@pytest.fixture()
def client(db):
    from fastapi.testclient import TestClient

    from terramind.api.main import create_app
    from terramind.security.ratelimit import limiter

    limiter.reset()
    app = create_app(start_worker=False)
    with TestClient(app) as c:
        yield c


def register(client, email="analyst@example.org", org="Test Org", password="Correct-Horse-9-battery"):
    r = client.post("/api/auth/register", json={"email": email, "password": password, "organisation_name": org})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def auth(client):
    return register(client)


AOI = {
    "type": "Polygon",
    "coordinates": [[[73.050, 18.980], [73.070, 18.980], [73.070, 18.995], [73.050, 18.995], [73.050, 18.980]]],
}


def synthetic_s2_pair(tmp_path, change=True, shift_px=0.0, cloud=False, seed=0):
    """Two Sentinel-2-like 10-band GeoTIFFs (UTM 43N) covering AOI. TEST FIXTURE ONLY - not product data.

    The 'before' scene mixes vegetation and bare-soil reflectance spectra; the 'after' scene replaces a
    40x40 px block with a bright impervious-surface spectrum (when change=True)."""
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import shape

    from terramind.geo.grid import to_crs

    rng = np.random.default_rng(seed)
    g = to_crs(shape(AOI), 4326, 32643)
    l, b, r, t = g.bounds
    l, t = l - 400, t + 400
    W = H = int((max(r - l, t - b) + 800) // 10)
    veg = np.array([0.03, 0.06, 0.04, 0.10, 0.25, 0.30, 0.33, 0.35, 0.18, 0.09])
    soil = np.array([0.10, 0.13, 0.16, 0.19, 0.22, 0.24, 0.26, 0.27, 0.32, 0.27])
    imp = np.array([0.22, 0.24, 0.26, 0.27, 0.28, 0.28, 0.29, 0.29, 0.33, 0.31])
    yy, xx = np.mgrid[0:H, 0:W]
    parcels = np.kron(np.random.default_rng(99).random((H // 12 + 1, W // 12 + 1)), np.ones((12, 12)))[:H, :W]
    frac = 0.4 * (np.sin(xx / 13.0) * np.cos(yy / 17.0) + 1) / 2 + 0.6 * parcels  # smooth field + parcel edges
    base = frac[None] * veg[:, None, None] + (1 - frac[None]) * soil[:, None, None]
    before = base + rng.normal(0, 0.004, base.shape)
    after = base + rng.normal(0, 0.004, base.shape)
    if change:
        y0, x0 = H // 2 - 20, W // 2 - 20
        after[:, y0 : y0 + 40, x0 : x0 + 40] = imp[:, None, None] + rng.normal(0, 0.004, (10, 40, 40))
    if cloud:
        after[:, 10:60, 10:60] = 0.6
    paths = []
    for name, arr, sh in (("before", before, 0.0), ("after", after, shift_px)):
        p = tmp_path / f"{name}.tif"
        tr = from_origin(l + sh * 10, t, 10, 10)
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            width=W,
            height=H,
            count=10,
            dtype="uint16",
            crs="EPSG:32643",
            transform=tr,
            nodata=0,
        ) as ds:
            ds.write(np.clip(arr * 10000, 1, 65535).astype("uint16"))
        paths.append(p)
    return paths
