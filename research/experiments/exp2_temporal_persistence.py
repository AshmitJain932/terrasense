"""Experiment 2 - does temporal persistence separate lasting change from transient anomalies on REAL time series?

Design (semi-synthetic, stated plainly):
  * REAL data: Sentinel-2 L2A time series (Earth Search, 2022-2024) over 7 sites with different seasonality
    (cropland, rice, deciduous forest, savanna, desert, dense urban). Clouds, shadows, haze, phenology, gaps and
    SCL mask errors are real. Values are per-object means over clear pixels, exactly like
    pipeline/verify._object_series.
  * SYNTHETIC perturbation: for random 6x6-pixel objects we ADD a known offset to the object's index series:
      - none       : untouched series (any "persistent" verdict is spurious, or real unknown change - upper bound)
      - persistent : offset from the after-date onwards (lasting change, e.g. clearing / construction)
      - transient1 : offset on the after-date only (e.g. undetected cloud, smoke, ephemeral flooding)
      - transient2 : offset on the after-date and the next clear acquisition (a two-week event)
    Offsets of 0.10 / 0.20 / 0.30 index units, random sign. No imagery is fabricated; only index values are
    perturbed, and every result row says which scenario it came from.
  * Verifiers compared on the same series:
      - next_obs      : persistent if the first later clear observation still differs from the pre-change median
                        by >= half the after-date difference, same sign (a common heuristic);
      - static_kofn   : k-of-n (3 of 5) persistence vs a STATIC baseline (median, robust std of all pre obs);
      - terramind     : k-of-n (3 of 5) vs a seasonal HARMONIC baseline (ai/temporal.object_temporal_evidence).

    python research/experiments/exp2_temporal_persistence.py fetch   # ~1 h, cached under data_cache/exp2
    python research/experiments/exp2_temporal_persistence.py run     # seconds
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from shapely.geometry import box, mapping  # noqa: E402

from terramind.ai.temporal import object_temporal_evidence, persistence  # noqa: E402
from terramind.geo.grid import grid_for_area, utm_epsg_for  # noqa: E402
from terramind.geo.quality import spectral_indices  # noqa: E402

SITES = {
    "punjab_cropland": (75.85, 30.75),
    "bangladesh_rice": (89.40, 24.30),
    "bavaria_forest": (13.30, 48.95),
    "nairobi_savanna": (36.85, -1.40),
    "arizona_desert": (-112.90, 33.00),
    "mumbai_urban": (72.84, 19.06),
    "iowa_cropland": (-93.50, 42.00),
}
START, END = datetime(2022, 1, 1, tzinfo=UTC), datetime(2024, 12, 31, tzinfo=UTC)
HALF = 0.01  # degrees (~2.2 km chip)
CACHE = ROOT / "data_cache" / "exp2"
INDEX = "NDVI"


def fetch():
    from terramind.providers.stac import EarthSearchSentinel2

    prov = EarthSearchSentinel2()
    CACHE.mkdir(parents=True, exist_ok=True)
    for site, (lon, lat) in SITES.items():
        out = CACHE / f"{site}.npz"
        if out.exists():
            print("cached", site)
            continue
        g = box(lon - HALF, lat - HALF, lon + HALF, lat + HALF)
        grid = grid_for_area(g, utm_epsg_for(lon, lat))
        scenes = []
        for y in (2022, 2023, 2024):  # page by year (search limit 100 per request)
            scenes += prov.search(
                mapping(g),
                datetime(y, 1, 1, tzinfo=UTC),
                datetime(y, 12, 31, 23, 59, tzinfo=UTC),
                max_cloud=70,
                limit=100,
            )
        # one scene per day: prefer the tile that fully covers the chip (largest footprint overlap)
        from shapely.geometry import shape

        byday = {}
        for s in scenes:
            d = s.acquired_at.date()
            cov = shape(s.footprint).intersection(g).area / g.area
            if d not in byday or cov > byday[d][0]:
                byday[d] = (cov, s)
        scenes = [s for c, s in sorted(byday.values(), key=lambda x: x[1].acquired_at) if c > 0.99]
        print(f"{site}: {len(scenes)} scenes", flush=True)
        t0 = time.time()

        def mat(s):
            try:
                m = prov.materialise(s, grid)
            except Exception as e:  # noqa: BLE001
                print("  skip", s.item_id, str(e)[:80], flush=True)
                return None
            img = {b: m.data[i] for i, b in enumerate(m.band_names)}
            ndvi = spectral_indices(img)[INDEX].astype(np.float32)
            bad = m.masks["nodata"] | m.masks["cloud"] | m.masks["shadow"]
            return s.acquired_at.isoformat(), ndvi, bad

        with ThreadPoolExecutor(max_workers=4) as ex:
            res = [r for r in ex.map(mat, scenes) if r is not None]
        np.savez_compressed(
            out,
            dates=np.array([r[0] for r in res]),
            index=np.stack([r[1] for r in res]),
            bad=np.stack([r[2] for r in res]),
            meta=json.dumps({"lon": lon, "lat": lat, "half": HALF}),
        )
        print(f"  saved {len(res)} in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def object_series(dates, index, bad, y0, x0, s=6):
    vals = index[:, y0 : y0 + s, x0 : x0 + s]
    good = ~bad[:, y0 : y0 + s, x0 : x0 + s] & np.isfinite(vals)
    cf = good.reshape(len(dates), -1).mean(1)
    v = np.array([np.nanmean(vals[i][good[i]]) if good[i].any() else np.nan for i in range(len(dates))])
    return [
        {
            "date": d,
            "value": (float(v[i]) if np.isfinite(v[i]) else None),
            "clear_frac": float(cf[i]),
            "asset_id": str(i),
        }
        for i, d in enumerate(dates)
    ]


def perturb(series, after, scenario, delta):
    out = [dict(s) for s in series]
    usable = [i for i, s in enumerate(out) if s["value"] is not None and s["clear_frac"] >= 0.6]
    post = [i for i in usable if out[i]["date"] > after]
    ia = next(i for i in usable if out[i]["date"] == after)
    targets = {
        "none": [],
        "persistent": [ia] + [i for i in usable if out[i]["date"] > after],
        "transient1": [ia],
        "transient2": [ia] + post[:1],
    }[scenario]
    for i in targets:
        out[i]["value"] += delta
    return out


def next_obs_rule(series, before, after):
    u = [s for s in series if s["value"] is not None and s["clear_frac"] >= 0.6]
    pre = [s["value"] for s in u if s["date"] <= before]
    a = next(s["value"] for s in u if s["date"] == after)
    post = [s["value"] for s in u if s["date"] > after]
    if not pre or not post:
        return "insufficient_data"
    d = a - np.median(pre)
    d2 = post[0] - np.median(pre)
    return "persistent" if (np.sign(d2) == np.sign(d) and abs(d2) >= abs(d) / 2) else "transient"


def static_kofn(series, before, after):
    u = [s for s in series if s["value"] is not None and s["clear_frac"] >= 0.6]
    pre = np.array([s["value"] for s in u if s["date"] <= before])
    if len(pre) < 6:
        return "insufficient_data"
    med = np.median(pre)
    sd = max(1.4826 * np.median(np.abs(pre - med)), 0.02)
    a = next(s["value"] for s in u if s["date"] == after)
    sign = np.sign(a - med) or 1.0
    zs = [(s["value"] - med) / sd for s in u if s["date"] > after][:5]
    zs = [z if np.sign(z) == sign else 0.0 for z in zs]
    return persistence(np.array(zs))["status"]


def run(n_obj=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for site in SITES:
        z = np.load(CACHE / f"{site}.npz")
        dates = [datetime.fromisoformat(d) for d in z["dates"]]
        index, bad = z["index"], z["bad"]
        H, W = index.shape[1:]
        # candidate (before, after) pairs: after-dates spread over 2023 so seasonality differs; before = previous
        # clear-enough acquisition. Each object gets one pair.
        for k in range(n_obj):
            y0, x0 = int(rng.integers(0, H - 6)), int(rng.integers(0, W - 6))
            ser = object_series(dates, index, bad, y0, x0)
            usable = [s for s in ser if s["value"] is not None and s["clear_frac"] >= 0.6]
            cand = [
                i
                for i, s in enumerate(usable)
                if datetime(2023, 1, 1, tzinfo=UTC) <= s["date"] < datetime(2024, 1, 1, tzinfo=UTC) and i > 0
            ]
            if not cand:
                continue
            ia = int(rng.choice(cand))
            before, after = usable[ia - 1]["date"], usable[ia]["date"]
            for scen in ("none", "persistent", "transient1", "transient2"):
                for delta in (0.0,) if scen == "none" else (0.10, 0.20, 0.30):
                    d = delta * (1 if rng.random() < 0.5 else -1)
                    ps = perturb(ser, after, scen, d)
                    tm = object_temporal_evidence(ps, before, after, INDEX)
                    rows.append(
                        {
                            "site": site,
                            "obj": k,
                            "scenario": scen,
                            "delta": abs(d),
                            "after": after.date().isoformat(),
                            "n_pre": tm["n_baseline"],
                            "n_post": tm["n_post"],
                            "terramind": tm["status"],
                            "static_kofn": static_kofn(ps, before, after),
                            "next_obs": next_obs_rule(ps, before, after),
                            "after_z": tm.get("after_date_z"),
                        }
                    )
        print(site, "objects", len({r["obj"] for r in rows if r["site"] == site}), flush=True)
    return rows


def summarise(rows):
    methods = ("next_obs", "static_kofn", "terramind")
    out = {}
    groups = {}
    for r in rows:
        groups.setdefault((r["scenario"], r["delta"]), []).append(r)
    for (scen, delta), rs in sorted(groups.items()):
        key = f"{scen}@{delta:.2f}" if scen != "none" else "none"
        out[key] = {"n": len(rs)}
        for m in methods:
            st = [r[m] for r in rs]
            decided = [s for s in st if s != "insufficient_data"]
            out[key][m] = {
                "persistent": round(st.count("persistent") / len(st), 4),
                "transient": round(st.count("transient") / len(st), 4),
                "undetermined": round(st.count("undetermined") / len(st), 4),
                "not_diagnostic": round(st.count("not_diagnostic") / len(st), 4),
                "insufficient_data": round(st.count("insufficient_data") / len(st), 4),
                "persistent_given_decided": round(decided.count("persistent") / max(len(decided), 1), 4),
            }
    per_site = {}
    for site in SITES:
        rs = [r for r in rows if r["site"] == site]
        per_site[site] = {}
        for m in methods:

            def rate(scen, val):
                x = [r for r in rs if r["scenario"] == scen]
                return round(sum(r[m] == val for r in x) / max(len(x), 1), 4)

            per_site[site][m] = {
                "persistent_recall": rate("persistent", "persistent"),
                "persistent_called_transient": rate("persistent", "transient"),
                "persistent_not_diagnostic": rate("persistent", "not_diagnostic"),
                "transient1_false_persistent": rate("transient1", "persistent"),
                "transient2_false_persistent": rate("transient2", "persistent"),
                "none_false_persistent": rate("none", "persistent"),
                "insufficient": rate("persistent", "insufficient_data"),
            }
    # per site at the largest offset (0.30), full status distribution for TerraMind
    site_030 = {}
    for site in SITES:
        site_030[site] = {}
        for scen in ("none", "persistent", "transient1", "transient2"):
            x = [
                r for r in rows if r["site"] == site and r["scenario"] == scen and (scen == "none" or r["delta"] == 0.3)
            ]
            st = [r["terramind"] for r in x]
            site_030[site][scen] = {k: round(st.count(k) / max(len(st), 1), 3) for k in sorted(set(st))}
    return {"by_scenario": out, "by_site": per_site, "by_site_terramind_delta030": site_030}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        fetch()
    else:
        rows = run()
        res = {
            "design": __doc__.split("Design")[1].split("python research")[0].strip(),
            "index": INDEX,
            "period": [START.date().isoformat(), END.date().isoformat()],
            "n_rows": len(rows),
            "scene_counts": {s: int(len(np.load(CACHE / f"{s}.npz")["dates"])) for s in SITES},
            **summarise(rows),
        }
        (ROOT / "research" / "exp2_temporal_persistence.json").write_text(json.dumps(res, indent=1))
        import csv

        with open(ROOT / "research" / "exp2_temporal_rows.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(json.dumps(res["by_scenario"], indent=1))
