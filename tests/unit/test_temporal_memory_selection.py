"""build_temporal_memory keeps, per day, the tile that covers the area best (not a sliver of a neighbouring tile)."""

from datetime import UTC, datetime
from types import SimpleNamespace

from shapely.geometry import box, mapping

from terramind.pipeline import ingest
from terramind.providers.base import SceneRef


def _scene(item, day, fp, cloud):
    return SceneRef(
        "p",
        "sentinel-2-l2a",
        item,
        datetime(2024, 1, day, tzinfo=UTC),
        "sentinel-2",
        None,
        "L2A",
        cloud,
        mapping(fp),
        {},
        {},
    )


def test_prefers_covering_tile(monkeypatch):
    aoi = box(73.05, 18.98, 73.08, 19.005)
    scenes = [
        _scene("sliver", 1, box(73.0, 18.9, 73.06, 18.99), 0.1),  # touches ~10% of the area, cloud-free
        _scene("cover", 1, box(72.9, 18.9, 73.2, 19.1), 12.0),  # covers all of it, some cloud
        _scene("other-day", 2, box(72.9, 18.9, 73.2, 19.1), 5.0),
    ]
    got = []
    monkeypatch.setattr(ingest, "get_provider", lambda c: SimpleNamespace(search=lambda *a, **k: scenes))
    monkeypatch.setattr(ingest, "ingest_scene", lambda db, area, s, uid: (got.append(s.item_id), (None, True))[1])
    monkeypatch.setattr(ingest, "to_shape", lambda g: aoi)
    db = SimpleNamespace(commit=lambda: None, rollback=lambda: None)
    r = ingest.build_temporal_memory(
        db,
        SimpleNamespace(geom=None),
        "sentinel-2-l2a",
        datetime(2024, 1, 1, tzinfo=UTC),
        datetime(2024, 2, 1, tzinfo=UTC),
        60,
        10,
    )
    assert got == ["cover", "other-day"] and r["ingested"] == 2
