"""Compare heuristic cloud masks with Sen2Cor SCL cloud classes on real Sentinel-2 L2A scenes (Earth Search)."""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from datetime import UTC, datetime

import numpy as np
from scipy import ndimage
from shapely.geometry import box, mapping

from terramind.geo.grid import grid_for_area, utm_epsg_for
from terramind.providers.stac import EarthSearchSentinel2

SITES = {
    "mumbai": (72.95, 19.0),
    "delhi": (77.15, 28.6),
    "paris": (2.3, 48.85),
    "nairobi": (36.8, -1.3),
    "phoenix": (-112.05, 33.45),
    "dubai": (55.3, 25.1),
}
prov = EarthSearchSentinel2()


def raw_cloud(r):
    b, g, rd, s1 = r["B02"], r["B03"], r["B04"], r["B11"]
    mv = (b + g + rd) / 3
    wh = (abs(b - mv) + abs(g - mv) + abs(rd - mv)) / np.maximum(mv, 1e-6)
    ndsi = (g - s1) / np.maximum(g + s1, 1e-6)
    return (b > 0.18) & (mv > 0.2) & (wh < 0.7) & (ndsi < 0.4)


def new_cloud(r, ratio=0.8, minpx=100):
    c = raw_cloud(r) & (r["B02"] / np.maximum(r["B11"], 1e-6) > ratio)
    lab, n = ndimage.label(c, np.ones((3, 3)))
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
        c = np.isin(lab, np.where(sizes >= minpx)[0] + 1)
    return c


res = []
for name, (lon, lat) in SITES.items():
    g = box(lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05)
    grid = grid_for_area(g, utm_epsg_for(lon, lat))
    sc = prov.search(mapping(g), datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 12, 31, tzinfo=UTC), limit=100)
    sc = [s for s in sc if s.cloud_cover is not None]
    picks = (
        sorted([s for s in sc if 15 <= s.cloud_cover <= 70], key=lambda s: s.cloud_cover)[:2]
        + sorted([s for s in sc if s.cloud_cover < 3], key=lambda s: s.cloud_cover)[:1]
    )
    for s in picks:
        m = prov.materialise(s, grid)
        r = {b: m.data[i] for i, b in enumerate(m.band_names)}
        ok = ~m.masks["nodata"]
        scl = m.masks["cloud"] & ok
        for meth, c in (("old", raw_cloud(r)), ("new", new_cloud(r))):
            c = c & ok
            tp = (c & scl).sum()
            prec = tp / max(c.sum(), 1)
            rec = tp / max(scl.sum(), 1)
            res.append(
                {
                    "site": name,
                    "item": s.item_id,
                    "eo_cloud": s.cloud_cover,
                    "method": meth,
                    "scl_cloud_frac": float(scl.sum() / ok.sum()),
                    "heur_cloud_frac": float(c.sum() / ok.sum()),
                    "precision_vs_scl": float(prec),
                    "recall_vs_scl": float(rec),
                }
            )
            print(json.dumps(res[-1]), flush=True)
json.dump(res, open(str(ROOT / "research/cloud_mask_eval.json"), "w"), indent=1)
