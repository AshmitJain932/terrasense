"""Security behaviour of the HTTP surface."""

import pathlib
import re

import pytest

from tests.conftest import register

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_security_headers(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    for h in ("X-Content-Type-Options", "X-Frame-Options", "Content-Security-Policy", "Referrer-Policy"):
        assert h in r.headers
    assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
    assert re.fullmatch(r"[0-9a-f]{12}", r.headers["X-Request-ID"])


def test_rate_limit_returns_429(client, monkeypatch):
    from terramind.config import get_settings

    monkeypatch.setattr(get_settings(), "auth_rate_limit_per_minute", 3)
    codes = [
        client.post("/api/auth/login", json={"email": "x@example.org", "password": "nope-nope-nope"}).status_code
        for _ in range(5)
    ]
    assert codes[:3] == [401, 401, 401] and codes[3] == 429


def test_errors_do_not_leak_internals(client):
    h = register(client)
    r = client.get("/api/projects/not-a-uuid", headers=h)
    assert r.status_code == 422 and "Traceback" not in r.text and "sqlalchemy" not in r.text.lower()


def test_sql_injection_in_filters_is_inert(client):
    h = register(client)
    r = client.get("/api/observations", headers=h, params={"category": "x' OR '1'='1"})
    assert r.status_code == 200 and r.json() == []
    r = client.get("/api/observations", headers=h, params={"bbox": "0,0,1,1); DROP TABLE users;--"})
    assert r.status_code == 422
    assert client.get("/api/auth/me", headers=h).status_code == 200


def test_ingest_rejects_unlisted_hosts(client):
    """Ingest only fetches from the allow-listed provider hosts, never from user-supplied URLs (SSRF)."""
    from tests.conftest import AOI

    h = register(client)
    p = client.post("/api/projects", headers=h, json={"name": "x"}).json()
    a = client.post(f"/api/projects/{p['id']}/areas", headers=h, json={"name": "a", "geometry": AOI}).json()
    evil = {
        "collection": "sentinel-2-l2a",
        "item_ids": ["X"],
        "scenes": [
            {
                "provider": "earth-search",
                "collection": "sentinel-2-l2a",
                "item_id": "X",
                "datetime": "2024-01-01T00:00:00Z",
                "geometry": AOI,
                "cloud_cover": 1,
                "assets": {"red": "http://169.254.169.254/latest/meta-data/"},
                "properties": {},
            }
        ],
    }
    r = client.post(f"/api/areas/{a['id']}/ingest", headers=h, json=evil)
    assert r.status_code == 422, r.text
    good_scene = {
        "provider": "earth-search",
        "collection": "sentinel-2-l2a",
        "item_id": "X",
        "acquired_at": "2024-01-01T00:00:00+00:00",
        "sensor": "sentinel-2",
        "platform": "sentinel-2a",
        "processing_level": "L2A",
        "cloud_cover": 1.0,
        "footprint": AOI,
        "properties": {},
        "assets": {"B04": {"href": "https://sentinel-cogs.s3.us-west-2.amazonaws.com/x/B04.tif"}},
    }
    for href in (
        "http://169.254.169.254/latest/meta-data/",
        "https://sentinel-cogs.s3.us-west-2.amazonaws.com.evil.io/x",
        "https://user@sentinel-cogs.s3.us-west-2.amazonaws.com/x",
        "file:///etc/passwd",
        "https://sentinel-cogs.s3.us-west-2.amazonaws.com:8443/x",
    ):
        bad = {**good_scene, "assets": {"B04": {"href": href}}}
        r = client.post(
            f"/api/areas/{a['id']}/ingest",
            headers=h,
            json={"collection": "sentinel-2-l2a", "item_ids": ["X"], "scenes": [bad]},
        )
        assert r.status_code == 422, href
    for assets in ({"B04": "http://169.254.169.254/"}, {"B04": {}}, {}):
        r = client.post(
            f"/api/areas/{a['id']}/ingest",
            headers=h,
            json={"collection": "sentinel-2-l2a", "item_ids": ["X"], "scenes": [{**good_scene, "assets": assets}]},
        )
        assert r.status_code == 422, assets
    r = client.post(
        f"/api/areas/{a['id']}/ingest",
        headers=h,
        json={"collection": "sentinel-2-l2a", "item_ids": ["X"], "scenes": [good_scene]},
    )
    assert r.status_code == 202, r.text


def test_production_settings_refuse_unsafe_defaults(monkeypatch):
    from terramind.config import Settings

    s = Settings(env="production", secret_key="x" * 40, database_url="postgresql+psycopg://u:terramind_dev@db/t")
    with pytest.raises(RuntimeError):
        s.assert_production_safe()


def test_no_secrets_committed():
    """No API keys or private keys in tracked source files."""
    pats = [
        re.compile(p) for p in (r"sk-ant-[A-Za-z0-9_-]{20,}", r"AKIA[0-9A-Z]{16}", r"-----BEGIN (RSA |EC )?PRIVATE KEY")
    ]
    bad = []
    for f in ROOT.rglob("*"):
        if any(part in {".git", "node_modules", ".venv", "data_cache", "var", "models", "dist"} for part in f.parts):
            continue
        if f.is_file() and f.suffix in {
            ".py",
            ".ts",
            ".tsx",
            ".json",
            ".yml",
            ".yaml",
            ".md",
            ".toml",
            ".env",
            ".example",
            ".ini",
        }:
            t = f.read_text(errors="ignore")
            bad += [str(f) for p in pats if p.search(t)]
    assert not bad, bad
