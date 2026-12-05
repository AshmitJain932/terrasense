"""Experiment 3 - cross-sensor verification of surface water (Sentinel-1 vs Sentinel-2), Sen1Floods11.

Question: does requiring agreement between two physically independent sensors make "water" claims more
reliable, and does the platform avoid claiming corroboration that is not there?

Data: Sen1Floods11 hand-labelled chips (Bonafilia et al., CVPR-W 2020; CC BY 4.0), 512x512 at ~10 m:
S1 VV/VH gamma0 dB, S2 L1C 13 bands (DN/10000), labels -1 (no data) / 0 / 1. The official splits are used:
train (thresholds fitted here ONLY), valid (unused), test, and Bolivia (a whole country held out of the dataset's
splits, used as the out-of-distribution test).

Methods (all from backend/terramind/ai/water.py and geo/quality.py; no learned model):
  * S2 water: MNDWI > t_opt on pixels the heuristic cloud/shadow mask marks clear;
  * S1 water: despeckled VV < t_sar;
  * fusion strategies: s2_naive (cloud = dry), s1_only, OR, AND, quality_aware (S2 where clear else S1),
    and the TerraMind state policy (claims for corroborated or single-sensor pixels; disputed = no claim).
Metrics: pixel IoU/F1 for water with chip-level bootstrap 95 % CIs; per-state label purity ("corroboration
precision"); coverage of the abstaining policy; behaviour under the cloud mask.

    python research/experiments/exp3_cross_sensor.py --root data_cache/sen1floods11 --out research/exp3_cross_sensor.json
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np
import rasterio

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "backend"))
from terramind.ai.sar import despeckle_db  # noqa: E402
from terramind.ai.water import STATES, fuse_states  # noqa: E402
from terramind.geo.quality import heuristic_cloud_shadow  # noqa: E402

S2_IDX = {"B02": 1, "B03": 2, "B04": 3, "B08": 7, "B11": 11, "B12": 12}
SPLITS = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}


def chip_ids(root: pathlib.Path, split: str) -> list[str]:
    with open(root / "flood_handlabeled" / SPLITS[split]) as f:
        return [r[0].replace("_S1Hand.tif", "") for r in csv.reader(f) if r]


def load_chip(root: pathlib.Path, cid: str) -> dict:
    with rasterio.open(root / "S1Hand" / f"{cid}_S1Hand.tif") as ds:
        s1 = ds.read().astype(np.float32)
    with rasterio.open(root / "S2Hand" / f"{cid}_S2Hand.tif") as ds:
        s2 = ds.read().astype(np.float32) / 10000.0
    with rasterio.open(root / "LabelHand" / f"{cid}_LabelHand.tif") as ds:
        lab = ds.read(1)
    img = {k: s2[i] for k, i in S2_IDX.items()}
    s2_present = (s2[[1, 2, 3, 7, 11]] > 0).all(0)
    qa = heuristic_cloud_shadow(img)
    with np.errstate(invalid="ignore", divide="ignore"):
        mndwi = (img["B03"] - img["B11"]) / (img["B03"] + img["B11"])
    opt_valid = s2_present & np.isfinite(mndwi) & ~qa["cloud"] & ~qa["shadow"]
    vv = despeckle_db(np.where(np.isfinite(s1[0]), s1[0], np.nan), 5)
    return {
        "id": cid,
        "label": lab,
        "mndwi": mndwi,
        "opt_valid": opt_valid,
        "s2_present": s2_present,
        "cloud": qa["cloud"] & s2_present,
        "shadow": qa["shadow"] & s2_present,
        "vv": vv,
        "sar_valid": np.isfinite(vv),
    }


def f1_curve(pos_vals: np.ndarray, neg_vals: np.ndarray, grid: np.ndarray, greater: bool):
    """F1 of 'water' for each threshold in grid (pred = v > t if greater else v < t)."""
    pos, neg = np.sort(pos_vals), np.sort(neg_vals)
    if greater:
        tp = pos.size - np.searchsorted(pos, grid, side="right")
        fp = neg.size - np.searchsorted(neg, grid, side="right")
    else:
        tp = np.searchsorted(pos, grid, side="left")
        fp = np.searchsorted(neg, grid, side="left")
    fn = pos.size - tp
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def confusion(pred: np.ndarray, lab: np.ndarray, where: np.ndarray) -> np.ndarray:
    m = where & (lab >= 0)
    p, y = pred[m], lab[m] == 1
    return np.array([np.sum(p & y), np.sum(p & ~y), np.sum(~p & y), np.sum(~p & ~y)], dtype=np.int64)


def scores(c: np.ndarray) -> dict:
    tp, fp, fn, tn = c
    return {
        "iou": tp / max(tp + fp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "accuracy": (tp + tn) / max(c.sum(), 1),
    }


def boot(per_chip: np.ndarray, rng, n=1000) -> dict:
    """per_chip: (n_chips, 4) confusion counts. Point estimate pooled; CI by resampling chips."""
    pt = scores(per_chip.sum(0))
    idx = rng.integers(0, len(per_chip), size=(n, len(per_chip)))
    bs = [scores(per_chip[i].sum(0)) for i in idx]
    out = {}
    for k in ("iou", "f1", "precision", "recall"):
        v = np.array([b[k] for b in bs])
        out[k] = round(float(pt[k]), 4)
        out[k + "_ci95"] = [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    out["accuracy"] = round(float(pt["accuracy"]), 4)
    out["n_labelled_px"] = int(per_chip.sum())
    return out


def evaluate(chips: list[dict], t_opt: float, t_sar: float, rng) -> dict:
    strategies = ["s2_clear_only", "s2_naive", "s1_only", "or", "and", "quality_aware", "terramind_claims"]
    conf = {s: [] for s in strategies}
    state_counts = np.zeros((len(STATES), 2), np.int64)  # [state, label water?]
    cloud_conf = {"s2_on_flagged_cloud": np.zeros(4, np.int64), "s1_on_flagged_cloud": np.zeros(4, np.int64)}
    coverage = [0, 0]
    for ch in chips:
        lab = ch["label"]
        ow = (ch["mndwi"] > t_opt) & ch["opt_valid"]
        sw = (ch["vv"] < t_sar) & ch["sar_valid"]
        st = fuse_states(ow, ch["opt_valid"], sw, ch["sar_valid"])
        lab_ok = lab >= 0
        everywhere = np.ones_like(lab_ok)
        s2n = (ch["mndwi"] > t_opt) & ch["s2_present"]  # cloud ignored: what a pipeline without a QA mask does
        qa_fused = np.where(ch["opt_valid"], ow, sw)
        claims = np.isin(st, [2, 5, 7])
        claimed = np.isin(st, [1, 2, 5, 6, 7, 8])
        conf["s2_clear_only"].append(confusion(ow, lab, ch["opt_valid"]))
        conf["s2_naive"].append(confusion(s2n, lab, everywhere))
        conf["s1_only"].append(confusion(sw, lab, everywhere))
        conf["or"].append(confusion(ow | sw, lab, everywhere))
        conf["and"].append(confusion(ow & sw, lab, everywhere))
        conf["quality_aware"].append(confusion(qa_fused, lab, everywhere))
        conf["terramind_claims"].append(confusion(claims, lab, claimed))
        coverage[0] += int(np.sum(claimed & lab_ok))
        coverage[1] += int(lab_ok.sum())
        for k in STATES:
            m = (st == k) & lab_ok
            state_counts[k] += [int(np.sum(m & (lab == 0))), int(np.sum(m & (lab == 1)))]
        cl = ch["cloud"]
        cloud_conf["s2_on_flagged_cloud"] += confusion(s2n, lab, cl)
        cloud_conf["s1_on_flagged_cloud"] += confusion(sw, lab, cl)
    res = {"n_chips": len(chips), "strategies": {s: boot(np.stack(conf[s]), rng) for s in strategies}}
    res["terramind_claims_coverage"] = round(coverage[0] / max(coverage[1], 1), 4)
    purity = {}
    for k, name in STATES.items():
        dry, wet = state_counts[k]
        n = dry + wet
        purity[name] = {"n_px": int(n), "label_water_fraction": round(wet / n, 4) if n else None}
    res["state_purity"] = purity
    cw, cd = state_counts[2], state_counts[1]
    res["corroboration"] = {
        "water_claims_corroborated_precision": purity["corroborated_water"]["label_water_fraction"],
        "false_corroboration_rate_water": round(cw[0] / max(cw.sum(), 1), 4),
        "false_corroboration_rate_dry": round(cd[1] / max(cd.sum(), 1), 4),
        "single_sensor_water_precision": {
            "sar_only": purity["sar_only_water"]["label_water_fraction"],
            "optical_only": purity["optical_only_water"]["label_water_fraction"],
        },
        "disputed_label_water_fraction": {
            "optical_says_water": purity["disputed_optical_water"]["label_water_fraction"],
            "sar_says_water": purity["disputed_sar_water"]["label_water_fraction"],
        },
    }
    res["cloud"] = {
        k: {**{m: round(float(v), 4) for m, v in scores(c).items()}, "n_labelled_px": int(c.sum())}
        for k, c in cloud_conf.items()
    }
    lab_px = sum(int((c["label"] >= 0).sum()) for c in chips)
    res["cloud"]["flagged_cloud_fraction_of_labelled"] = round(
        sum(int((c["cloud"] & (c["label"] >= 0)).sum()) for c in chips) / max(lab_px, 1), 4
    )
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_cache/sen1floods11")
    ap.add_argument("--out", default="research/exp3_cross_sensor.json")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    root = pathlib.Path(a.root)
    rng = np.random.default_rng(0)
    t0 = time.time()
    data = {s: [load_chip(root, c) for c in chip_ids(root, s)] for s in ("train", "test", "bolivia")}
    print(f"loaded {[(k, len(v)) for k, v in data.items()]} in {time.time() - t0:.0f}s", flush=True)

    # ---- threshold fitting on the train split only (pooled pixels, max F1 per sensor)
    tr = data["train"]
    g_opt = np.round(np.arange(-0.4, 0.6001, 0.025), 3)
    g_sar = np.round(np.arange(-26, -8.999, 0.5), 2)

    def vals(key, valid_key, y):
        return np.concatenate([c[key][c[valid_key] & (c["label"] == y)] for c in tr])

    f_opt = f1_curve(vals("mndwi", "opt_valid", 1), vals("mndwi", "opt_valid", 0), g_opt, greater=True)
    f_sar = f1_curve(vals("vv", "sar_valid", 1), vals("vv", "sar_valid", 0), g_sar, greater=False)
    t_opt, t_sar = float(g_opt[np.argmax(f_opt)]), float(g_sar[np.argmax(f_sar)])
    print(
        f"fitted on train: t_mndwi={t_opt} (F1 {f_opt.max():.3f})  t_vv={t_sar} dB (F1 {f_sar.max():.3f})", flush=True
    )

    out = {
        "dataset": "Sen1Floods11 hand-labelled (v1.1), official splits",
        "thresholds_fitted_on": "train",
        "t_mndwi": t_opt,
        "t_vv_db": t_sar,
        "train_f1_at_threshold": {"s2": round(float(f_opt.max()), 4), "s1": round(float(f_sar.max()), 4)},
        "cloud_mask": "terramind heuristic_cloud_shadow (no provider mask: S2Hand is L1C without SCL)",
        "despeckle": "5x5 boxcar in linear power",
        "bootstrap": f"{a.boot} chip resamples",
    }
    for split in ("test", "bolivia"):
        out[split] = evaluate(data[split], t_opt, t_sar, rng)
        s = out[split]["strategies"]
        print(
            split, {k: (v["iou"], v["f1"]) for k, v in s.items()}, "coverage", out[split]["terramind_claims_coverage"]
        )
        print("  corroboration", out[split]["corroboration"])
        print("  cloud", out[split]["cloud"])
    pathlib.Path(a.out).write_text(json.dumps(out, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
