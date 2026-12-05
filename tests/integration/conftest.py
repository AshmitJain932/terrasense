"""Integration fixtures: a seeded org with an area and two uploaded Sentinel-2-like scenes."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from tests.conftest import AOI, register, synthetic_s2_pair

S2_BANDS = "B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12"


class SpectralDifferenceDouble:
    """TEST DOUBLE for the change ensemble: a deterministic spectral-difference detector.

    Integration tests exercise the pipeline mechanics (grids, objects, evidence, persistence, provenance) and must
    not depend on gitignored trained weights. Detection *quality* is measured by research/benchmarks, not here."""

    name, version_id, arch = "test-double-spectral-difference", "test0000", "spectral_difference"
    members = [None]
    member_hashes: list[str] = []
    temperature, bias = 1.0, 0.0
    card = {"name": name, "arch": arch, "note": "test double"}

    def predict(self, a, b):
        mag = ndimage.uniform_filter(np.sqrt(((b - a) ** 2).mean(0)), 3)
        prob = 1 / (1 + np.exp(-(mag - 0.5) * 10))
        z = np.zeros_like(prob)
        ent = -(prob * np.log(prob + 1e-9) + (1 - prob) * np.log(1 - prob + 1e-9))
        return {"prob": prob.astype(np.float32), "member_std": z, "mutual_info": z, "entropy": ent}


@pytest.fixture()
def model_double(monkeypatch):
    from terramind.pipeline import verify

    monkeypatch.setattr(
        verify, "get_models", lambda: (SpectralDifferenceDouble(), None, {"path": None, "sha256": None})
    )
    return SpectralDifferenceDouble


def upload(client, h, area_id, path, when, bands=S2_BANDS, sensor="sentinel-2", scale="0.0001"):
    with open(path, "rb") as fh:
        return client.post(
            f"/api/areas/{area_id}/upload",
            headers=h,
            files={"file": ("scene.tif", fh, "image/tiff")},
            data={"band_names": bands, "sensor": sensor, "acquired_at": when, "scale": scale},
        )


@pytest.fixture()
def seeded(client, tmp_path):
    h = register(client)
    p = client.post("/api/projects", headers=h, json={"name": "Airport works", "domain": "infrastructure"}).json()
    a = client.post(f"/api/projects/{p['id']}/areas", headers=h, json={"name": "Site A", "geometry": AOI})
    assert a.status_code == 201, a.text
    a = a.json()
    before, after = synthetic_s2_pair(tmp_path, change=True)
    rb = upload(client, h, a["id"], before, "2024-01-10T05:30:00Z")
    ra = upload(client, h, a["id"], after, "2024-03-10T05:30:00Z")
    assert rb.status_code == 201, rb.text
    assert ra.status_code == 201, ra.text
    return {"h": h, "project": p, "area": a, "before": rb.json(), "after": ra.json(), "tmp": tmp_path}


def run_jobs(max_jobs=10):
    from terramind.worker import run_one

    n = 0
    while n < max_jobs and run_one():
        n += 1
    return n
