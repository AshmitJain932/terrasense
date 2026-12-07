"""Experiments 1 & 4 (+ degradation robustness): fit the object verifier and policy on the OSCD validation cities,
then benchmark all methods on the 10 untouched OSCD test cities.

Protocol (no test-set leakage):
  1. Validation cities (train_02, train_07, train_11) - used for: per-model pixel thresholds, the TerraMind
     detection threshold, the object verifier (logistic regression) and the policy thresholds tau_supported /
     tau_reject. Policy thresholds are chosen on *leave-one-city-out cross-fitted* verifier probabilities.
  2. Test cities (OSCD test split) - evaluated once with every choice frozen.

Methods
  cva_otsu            classical change-vector analysis + Otsu threshold (unsupervised)
  fc_ef               FC-EF (Daudt et al. 2018), our re-implementation, trained on the same split
  bit_lite            transformer change model in the spirit of BIT (Chen et al. 2021), reduced size
  fc_siam_diff_single one FC-Siam-diff member (seed 0) - the single-model counterpart of the ensemble
  terramind_ensemble  5-member FC-Siam-diff deep ensemble + Platt calibration, every object accepted
  terramind_verify    the full TerraMind Verify decision: ensemble -> objects -> verifier -> evidence/policy;
                      only objects assessed "supported"/"corroborated" count as positive claims

Detector selection (fixed rule, decided before looking at test data): TerraMind uses the ensemble in --detectors
with the highest validation pixel F1. Other ensembles are reported as comparison methods.

Candidate pools: "model" (change-model objects) and "model+cva" (plus classical CVA objects that the model missed).
A verifier is fitted for each on the validation cities; the product pool is the one with the higher cross-fitted
validation F0.5. Both are reported on test (terramind_verify / terramind_verify_cva).

Verifier training data: validation objects on clean imagery plus 3 copies of each validation city with
"clouds_train" - a TRAINING-ONLY cloud+shadow generator that differs from the test "clouds" generator in scale,
coverage, opacity, spectrum and shadows, so the test condition stays a held-out cloud model.

Degradations (SYNTHETIC, applied to the test 'after' image only; ground truth unchanged):
  clouds   - smooth bright cloud blobs over ~15% of the scene (+ heuristic cloud mask available to TerraMind)
  shift1.5 - after image translated by 1.5 px (sub-pixel bilinear)
  noise    - additive Gaussian noise, sigma = 150 DN (~0.015 reflectance)

Outputs: research/benchmark_results.csv, research/benchmark_results.json, research/benchmark_objects.csv,
         models/s2_object_verifier/verifier.json, test_metrics in the ensemble card.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time
from datetime import UTC, datetime

import numpy as np
import torch
from scipy import ndimage

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from terramind.ai.change import candidate_objects, cva_detect
from terramind.ai.data import (
    OSCD_VAL_CITIES,
    S2_MODEL_BANDS,
    load_oscd,
    normalise_pair,
    split_train_val,
)
from terramind.ai.evidence import (
    PolicyConfig,
    alternative_explanations,
    assess,
    evidence_quality,
    spectral_category,
)
from terramind.ai.inference import load_ensemble, sha256_file, sliding_logits
from terramind.ai.metrics import (
    bootstrap_ci,
    brier,
    confusion,
    ece,
    label_objects,
    nll,
    object_truth,
    prf,
    risk_coverage,
    sum_confusions,
)
from terramind.ai.verifier import ObjectVerifier, object_features
from terramind.geo.quality import (
    apply_shift,
    estimate_shift,
    heuristic_cloud_shadow,
    spectral_indices,
)

MIN_PX = 6  # same as the product default (min_object_pixels)
OVERLAP = 0.25  # an object is "true" if >= 25% of its pixels are ground-truth change
PIX_KM2 = 100 / 1e6  # 10 m pixels
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.025), 3)
DATE = datetime(2018, 1, 1, tzinfo=UTC)  # OSCD dates are not in the mirror: seasonal reasoning is not exercised


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------------------------------------------ degradations
def degrade(img2: np.ndarray, kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = img2.astype(np.float32).copy()
    if kind == "none":
        return x
    if kind == "clouds":
        H, W = x.shape[1:]
        f = ndimage.gaussian_filter(rng.random((H, W)), 12)
        f = (f - f.mean()) / (f.std() + 1e-9)
        alpha = np.clip((f - np.quantile(f, 0.85)) / 0.4, 0, 1)  # ~15% of the scene, soft edges
        cloud_dn = np.array([4500, 4400, 4600, 4700, 4800, 4800, 4900, 4900, 3800, 2900], np.float32)[:, None, None]
        return x * (1 - alpha) + cloud_dn * alpha
    if kind == "clouds_train":
        # TRAINING ONLY (verifier fitting on validation cities). Deliberately unlike "clouds": random scale,
        # coverage and opacity, varied brightness/spectrum, and cloud shadows.
        H, W = x.shape[1:]
        f = ndimage.gaussian_filter(rng.random((H, W)), rng.uniform(4, 25))
        f = (f - f.mean()) / (f.std() + 1e-9)
        cover = rng.uniform(0.05, 0.35)
        alpha = np.clip((f - np.quantile(f, 1 - cover)) / rng.uniform(0.2, 0.8), 0, 1) * rng.uniform(0.6, 1.0)
        spec = rng.uniform(2500, 6000) * (1 + rng.normal(0, 0.08, 10))
        spec[8] *= rng.uniform(0.6, 0.9)  # B11
        spec[9] *= rng.uniform(0.45, 0.75)  # B12
        out = x * (1 - alpha) + spec.astype(np.float32)[:, None, None] * alpha
        if rng.random() < 0.6:
            dy, dx = (int(v) for v in rng.integers(5, 25, 2))
            shadow = np.roll(alpha, (dy, dx), (0, 1)) * (1 - alpha)
            out = out * (1 - rng.uniform(0.3, 0.6) * shadow)
        return out.astype(np.float32)
    if kind == "shift1.5":
        s = apply_shift(x, 1.5, 0.0)
        return np.where(np.isfinite(s), s, x)  # edge column: keep original values
    if kind == "noise":
        return np.clip(x + rng.normal(0, 150, x.shape), 0, None).astype(np.float32)
    raise ValueError(kind)


def refl_dict(img: np.ndarray) -> dict[str, np.ndarray]:
    return {b: img[i].astype(np.float32) / 10000.0 for i, b in enumerate(S2_MODEL_BANDS)}


# ------------------------------------------------------------------------------------------------ inference
DEVICE = "cpu"  # set from --device in main()


def ens_key(d: str) -> str:
    return d.removeprefix("s2_")


def ens_prob(ens, an, bn):
    L = np.stack([sliding_logits(m, an, bn) for m in ens.members])
    return sigmoid(L / ens.temperature + ens.bias).mean(0)


def select_detector(models_dir: pathlib.Path, candidates: list[str], val) -> tuple[str, dict]:
    """Fixed rule: the candidate ensemble with the best validation pixel F1 (best threshold per model)."""
    scores = {}
    for d in candidates:
        if not (models_dir / d / "card.json").exists():
            print(f"WARNING: detector candidate {d} missing", flush=True)
            continue
        ens = load_ensemble(models_dir / d, DEVICE)
        probs = [ens_prob(ens, *normalise_pair(p.image1, p.image2)) for p in val]
        scores[d] = best_threshold(probs, [p.mask.astype(bool) for p in val])
    best = max(scores, key=lambda k: scores[k][1])
    return best, {k: {"threshold": v[0], "val_pixel_f1": v[1]} for k, v in scores.items()}


class Runner:
    def __init__(self, models_dir: pathlib.Path, detector: str = "s2_fc_siam_diff_ens", compare=(), baselines=True):
        self.ens = load_ensemble(models_dir / detector, DEVICE)
        self.compare, self.singles, self.fcsd_member0 = {}, {}, None
        if not baselines:  # cross-validation protocol: TerraMind methods only
            return
        for d in compare:
            if d != detector and (models_dir / d / "card.json").exists():
                self.compare[ens_key(d)] = load_ensemble(models_dir / d, DEVICE)
        fcsd = "s2_fc_siam_diff_ens"
        if detector == fcsd:
            self.fcsd_member0 = self.ens.members[0]
        elif (models_dir / fcsd / "card.json").exists():
            self.fcsd_member0 = load_ensemble(models_dir / fcsd, DEVICE).members[0]
        else:
            print(f"WARNING: {fcsd} missing - fc_siam_diff_single will be skipped", flush=True)
        for name, d in (("fc_ef", "s2_fc_ef"), ("bit_lite", "s2_bit_lite")):
            if (models_dir / d / "card.json").exists():
                self.singles[name] = load_ensemble(models_dir / d, DEVICE).members[0]
            else:
                print(f"WARNING: {d} missing - {name} will be skipped", flush=True)

    def run(self, a_raw, b_raw, coregister: bool, ens=None):
        """Return per-method score maps for one pair (+ the TerraMind context needed for verification).

        ``ens`` overrides the TerraMind ensemble (cross-validation: the fold model that never saw this city)."""
        ens = ens or self.ens
        out = {}
        t0 = time.perf_counter()
        an, bn = normalise_pair(a_raw, b_raw)
        mag, cva_mask, _ = cva_detect(an, bn)
        out["cva_otsu"] = {"mask": cva_mask, "score": mag, "seconds": time.perf_counter() - t0}
        for name, m in self.singles.items():
            t0 = time.perf_counter()
            out[name] = {"prob": sigmoid(sliding_logits(m, an, bn)), "seconds": time.perf_counter() - t0}
        for name, e in self.compare.items():
            t0 = time.perf_counter()
            out[name] = {"prob": ens_prob(e, an, bn), "seconds": time.perf_counter() - t0}
        if self.fcsd_member0 is not None:
            out["fc_siam_diff_single"] = {"prob": sigmoid(sliding_logits(self.fcsd_member0, an, bn)), "seconds": None}
        # TerraMind: optional co-registration exactly as the product pipeline does it
        t0 = time.perf_counter()
        ra, rb = refl_dict(a_raw), refl_dict(b_raw)
        valid = np.ones(a_raw.shape[1:], bool)
        sh = estimate_shift(ra["B08"], rb["B08"], valid)
        applied = False
        b2 = b_raw.astype(np.float32)
        if coregister and sh["reliable"] and 0.25 <= np.hypot(sh["dx"], sh["dy"]) <= 3.0:
            s = apply_shift(b2, sh["dx"], sh["dy"])
            b2 = np.where(np.isfinite(s), s, b2)
            rb = refl_dict(b2)
            applied = True
        resid = estimate_shift(ra["B08"], rb["B08"], valid)
        reg = {
            "reliable": sh["reliable"],
            "applied": applied,
            "residual_px": float(np.hypot(resid["dx"], resid["dy"]))
            if applied
            else float(np.hypot(sh["dx"], sh["dy"])),
        }
        an2, bn2 = normalise_pair(a_raw, b2)
        logits = [sliding_logits(m, an2, bn2) for m in ens.members]
        L = np.stack(logits)
        P_cal = sigmoid(L / ens.temperature + ens.bias)
        p = P_cal.mean(0)
        ent = lambda q: (
            -(
                np.clip(q, 1e-7, 1) * np.log(np.clip(q, 1e-7, 1))
                + np.clip(1 - q, 1e-7, 1) * np.log(np.clip(1 - q, 1e-7, 1))
            )
        )
        pred = {"prob": p, "member_std": P_cal.std(0), "mutual_info": np.clip(ent(p) - ent(P_cal).mean(0), 0, None)}
        out["terramind_ensemble"] = {
            "prob": p,
            "prob_uncal": sigmoid(L).mean(0),
            "pred": pred,
            "an": an2,
            "bn": bn2,
            "ra": ra,
            "rb": rb,
            "reg": reg,
            "logits": L,
            "seconds": time.perf_counter() - t0,
        }
        return out


# ------------------------------------------------------------------------------------------------ helpers
def best_threshold(probs, masks):
    best = (0.5, -1)
    for t in THRESHOLDS:
        f1 = prf(sum_confusions([confusion(p >= t, m) for p, m in zip(probs, masks)]))["f1"]
        if f1 > best[1]:
            best = (float(t), f1)
    return best


def objects_for(ctx, thr, gt, use_cva):
    """Candidate objects + features + truth for one pair, exactly as the product pipeline builds them."""
    valid = np.ones(gt.shape, bool)
    lab, n, cva_only, cva_rel = candidate_objects(ctx["prob"], thr, ctx["an"], ctx["bn"], valid, MIN_PX, use_cva)
    mb, ma = heuristic_masks(ctx["ra"]), heuristic_masks(ctx["rb"])
    cloud = mb["cloud"] | mb["shadow"] | ma["cloud"] | ma["shadow"]
    feats = object_features(
        lab,
        n,
        ctx["pred"],
        spectral_indices(ctx["ra"]),
        spectral_indices(ctx["rb"]),
        ctx["an"],
        ctx["bn"],
        cloud,
        cva_rel,
        cva_only,
    )
    truth = object_truth(lab, n, gt, OVERLAP)
    return lab, n, feats, truth, mb, ma


def gt_recall(lab_accept: np.ndarray, gt: np.ndarray):
    glab, gn = label_objects(gt, 1)
    if gn == 0:
        return 0, 0
    hit = ndimage.maximum((lab_accept > 0).astype(float), glab, index=np.arange(1, gn + 1))
    return int((np.asarray(hit) > 0).sum()), int(gn)


def verify_objects(lab, feats, verifier_p, ctx, cfg, masks_b, masks_a):
    out = []
    for f, mc in zip(feats, verifier_p):
        om = lab == f["label"]
        eq = evidence_quality(om, masks_b, masks_a, ctx["reg"], None)
        alts = alternative_explanations(f, eq, DATE, DATE, cfg, None, None)
        status, _ = assess(float(mc), eq, alts, None, None, cfg)
        out.append(
            {
                "status": status,
                "eq": eq["score"],
                "level": eq["level"],
                "category": spectral_category(f),
                "alts": [a["code"] for a in alts],
            }
        )
    return out


def heuristic_masks(refl):
    m = heuristic_cloud_shadow(refl)
    m["_method"] = "heuristic"
    return m


# ------------------------------------------------------------------------------------------------ main
POOLS = {"model": False, "model+cva": True}
VAL_AUG = [("none", 0), ("clouds_train", 11), ("clouds_train", 12), ("clouds_train", 13)]


def fit_pool(rows, n_cities):
    """Cross-fitted verifier, policy thresholds and final verifier for one candidate pool (validation only)."""
    yv = np.array([r["truth"] for r in rows], bool)
    cities = np.array([r["city"] for r in rows])
    conds = np.array([r["cond"] for r in rows])
    fv = [r["feat"] for r in rows]
    # every (city, condition) cell gets equal total weight: base rates differ ~15x between validation cities
    w = np.zeros(len(rows))
    for c in set(cities):
        for k in set(conds):
            m = (cities == c) & (conds == k)
            w[m] = 1 / max(m.sum(), 1)
    cross = np.zeros(len(rows))
    for c in range(n_cities):
        tr, te = cities != c, cities == c
        if te.any() and len(set(yv[tr])) == 2:
            cross[te] = ObjectVerifier.fit([fv[j] for j in np.where(tr)[0]], yv[tr], sample_weight=w[tr]).predict_proba(
                [fv[j] for j in np.where(te)[0]]
            )

    # tau_supported maximises F0.5 of the objects the FULL policy assesses "supported" (cross-fitted probabilities);
    # tau_reject: <= 5% of true validation objects fall below it.
    def f_beta(tau, beta=0.5):
        cfg_t = PolicyConfig(tau_supported=tau, tau_reject=min(0.2, tau / 2))
        acc = np.array(
            [assess(float(pv), r["eq"], r["alts"], None, None, cfg_t)[0] == "supported" for pv, r in zip(cross, rows)],
            bool,
        )
        tp = (acc & yv).sum()
        prec = tp / max(acc.sum(), 1)
        rec = tp / max(yv.sum(), 1)
        return (1 + beta**2) * prec * rec / max(beta**2 * prec + rec, 1e-9), float(prec), float(rec)

    sweep = {float(t): f_beta(float(t)) for t in THRESHOLDS}
    tau_sup = max(sweep, key=lambda t: sweep[t][0])
    tau_rej = float(min(np.quantile(cross[yv], 0.05) if yv.any() else 0.2, tau_sup - 0.1))
    tau_rej = max(round(tau_rej, 3), 0.01)
    diag = {
        "n_objects": len(rows),
        "n_true": int(yv.sum()),
        "cross_fitted_val_auc": _auc(cross, yv),
        "cross_fitted_val_auc_by_condition": {c: _auc(cross[conds == c], yv[conds == c]) for c in sorted(set(conds))},
        "cross_fitted_val_auc_per_city": {
            f"{c}/{k}": _auc(cross[(cities == c) & (conds == k)], yv[(cities == c) & (conds == k)])
            for c in sorted(set(cities))
            for k in sorted(set(conds))
        },
        "best_f05": sweep[tau_sup][0],
    }
    final = ObjectVerifier.fit(fv, yv, sample_weight=w)
    return final, {"tau_supported": tau_sup, "tau_reject": tau_rej}, sweep, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data_cache/oscd/npz"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "research"))
    ap.add_argument("--conditions", nargs="+", default=["none", "clouds", "shift1.5", "noise"])
    ap.add_argument("--detectors", nargs="+", default=["s2_fc_siam_diff_ens", "s2_siam_resnet18_ssl4eo_ens"])
    ap.add_argument(
        "--compare",
        nargs="+",
        default=["s2_fc_siam_diff_ens", "s2_siam_resnet18_ssl4eo_ens", "s2_siam_resnet18_scratch"],
    )
    ap.add_argument("--val-only", action="store_true", help="stop after validation fitting (development)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--cv-dir",
        default=None,
        help="cross-validation protocol: folds.json + fold_<k>/ ensembles; the detector is --detectors[0] "
        "(trained on all 14 training cities) and calibration, thresholds, verifier and policy are fitted on "
        "out-of-fold predictions for all 14 cities",
    )
    ap.add_argument(
        "--verifier-dir", default=None, help="where to write the verifier (default models/s2_object_verifier)"
    )
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    global DEVICE
    DEVICE = a.device
    models_dir, out_dir = pathlib.Path(a.models), pathlib.Path(a.out)
    test = load_oscd(a.data, "test")
    fold_of = {}
    if a.cv_dir:
        # ---------------- 1a. cross-validation: every training city is predicted by a model that never saw it
        cv_dir = pathlib.Path(a.cv_dir)
        folds = json.loads((cv_dir / "folds.json").read_text())["folds"]
        val = load_oscd(a.data, "train")
        assert sorted(c for f in folds for c in f) == sorted(p.name for p in val), "folds must cover all cities"
        fold_ens = [load_ensemble(cv_dir / f"fold_{k}", DEVICE) for k in range(len(folds))]
        for k, f in enumerate(folds):
            for c in f:
                fold_of[c] = fold_ens[k]
                assert c in fold_ens[k].card["training"]["excluded_cities"], f"fold {k} model saw {c}"
        detector = a.detectors[0]
        assert not json.loads((models_dir / detector / "card.json").read_text())["training"]["early_stopping"]
        R = Runner(models_dir, detector, (), baselines=False)
        from train_change_models import fit_platt

        oof = [R.run(p.image1, p.image2, True, ens=fold_of[p.name])["terramind_ensemble"]["logits"] for p in val]
        T, bias, nll0, nll1 = fit_platt([[lg[m] for lg in oof] for m in range(oof[0].shape[0])], val)
        for e in [*fold_ens, R.ens]:
            e.temperature, e.bias = T, bias
        card_p = models_dir / detector / "card.json"
        card = json.loads(card_p.read_text())
        card.update(temperature=T, bias=bias)
        card["calibration"] = {
            "method": "Platt (T, b) on out-of-fold ensemble predictions, all 14 OSCD training cities",
            "folds": folds,
            "oof_nll_before": nll0,
            "oof_nll_after": nll1,
        }
        card_p.write_text(json.dumps(card, indent=2))
        det_scores = {"protocol": f"cv-{len(folds)}fold", "platt": [T, bias], "oof_nll": [nll0, nll1]}
        print(f"cross-validation: {len(folds)} folds, Platt T={T:.3f} b={bias:.3f} NLL {nll0:.4f} -> {nll1:.4f}")
    else:
        _, val = split_train_val(load_oscd(a.data, "train"))
        assert {p.name for p in val} == set(OSCD_VAL_CITIES)
        # ---------------- 1. validation: detector, thresholds, verifier, policy, candidate pool
        detector, det_scores = select_detector(models_dir, a.detectors, val)
        print("detector selection (validation pixel F1):", det_scores, "->", detector, flush=True)
        R = Runner(models_dir, detector, a.compare)
    print(f"val={[p.name for p in val]} test={[p.name for p in test]}", flush=True)
    vruns = []
    for i, p in enumerate(val):
        for cond, seed in VAL_AUG:
            img_b = degrade(p.image2, cond, seed=seed + 100 * i)
            vruns.append((i, cond, R.run(p.image1, img_b, True, ens=fold_of.get(p.name)), p.mask))
    clean = [(o, gt) for _, c, o, gt in vruns if c == "none"]
    vmasks = [gt.astype(bool) for _, gt in clean]
    prob_methods = list(R.singles) + list(R.compare)
    prob_methods += ["fc_siam_diff_single"] if R.fcsd_member0 is not None else []
    prob_methods += ["terramind_ensemble"]
    thr = {name: best_threshold([o[name]["prob"] for o, _ in clean], vmasks) for name in prob_methods}
    print("val thresholds:", thr, flush=True)
    det_thr = thr["terramind_ensemble"][0]
    fitted = {}
    for pool, use_cva in POOLS.items():
        rows = []
        for i, cond, o, gt in vruns:
            ctx = o["terramind_ensemble"]
            lab, n, feats, truth, mb, ma = objects_for(ctx, det_thr, gt, use_cva)
            for f, t in zip(feats, truth):
                eq = evidence_quality(lab == f["label"], mb, ma, ctx["reg"], None)
                alts = alternative_explanations(f, eq, DATE, DATE, PolicyConfig(), None, None)
                rows.append({"city": i, "cond": cond, "feat": f, "truth": bool(t), "eq": eq, "alts": alts})
        fitted[pool] = fit_pool(rows, len(val))
        v, pol, _, diag = fitted[pool]
        print(f"pool {pool}: policy {pol} diag {diag}", flush=True)
        print("  coef:", dict(zip(v.features, np.round(v.coef, 3))), flush=True)
    chosen = max(fitted, key=lambda k: fitted[k][3]["best_f05"])
    print("product candidate pool (validation F0.5):", chosen, flush=True)
    vdir = pathlib.Path(a.verifier_dir) if a.verifier_dir else models_dir / "s2_object_verifier"
    vdir.mkdir(parents=True, exist_ok=True)
    verifier, policy, sweep, diag = fitted[chosen]
    verifier.meta = {
        "detection_threshold": det_thr,
        "policy": policy,
        "candidate_pool": chosen,
        "fit_on": [p.name for p in val],
        "protocol": "cross-validation (out-of-fold predictions)" if a.cv_dir else "3 validation cities",
        "fit_conditions": "clean + 3x clouds_train (training-only synthetic cloud/shadow generator) per city",
        **diag,
        "object_truth_overlap": OVERLAP,
        "min_object_pixels": MIN_PX,
        "policy_sweep_val": {str(k): v for k, v in sweep.items()},
        "pool_comparison_val": {k: v[3] for k, v in fitted.items()},
        "selection": "tau_supported maximises F0.5 of the full policy decision on leave-one-city-out cross-fitted "
        "verifier probabilities (fit cities); tau_reject = 5th percentile of true objects; pool = higher F0.5",
        "change_model": R.ens.name,
        "change_model_version": R.ens.version_id,
        "detector_selection_val": det_scores,
        "created": datetime.now(UTC).isoformat(),
    }
    verifier.save(vdir / "verifier.json")
    if a.val_only:
        return

    # ---------------- 2. test
    verify_methods = {"terramind_verify": "model", "terramind_verify_cva": "model+cva"}
    rows, obj_rows, per_city = [], [], {}
    for cond in a.conditions:
        units = {m: [] for m in ["cva_otsu", *prob_methods, *verify_methods]}
        calib = {m: ([], []) for m in [*prob_methods, "terramind_ensemble_uncal"]}
        obj_conf = {m: {"verifier": [], "p_mean": [], "truth": [], "city": []} for m in verify_methods}
        secs = {m: 0.0 for m in units}
        for k, p in enumerate(test):
            b_img = degrade(p.image2, cond, seed=1000 + k)
            gt = p.mask.astype(bool)
            o = R.run(p.image1, b_img, coregister=True)
            for name in units:
                if name in verify_methods:
                    continue
                if name == "cva_otsu":
                    mask = o[name]["mask"]
                else:
                    mask = o[name]["prob"] >= thr[name][0]
                    calib[name][0].append(o[name]["prob"].ravel())
                    calib[name][1].append(gt.ravel())
                c = confusion(mask, gt)
                lab, n = label_objects(mask, MIN_PX)
                tr = object_truth(lab, n, gt, OVERLAP)
                det, gn = gt_recall(lab, gt)
                units[name].append(
                    {
                        "city": p.name,
                        **c,
                        "obj": int(n),
                        "obj_tp": int(tr.sum()),
                        "gt_det": det,
                        "gt_n": gn,
                        "km2": gt.size * PIX_KM2,
                    }
                )
                if o[name].get("seconds"):
                    secs[name] += o[name]["seconds"]
            calib["terramind_ensemble_uncal"][0].append(o["terramind_ensemble"]["prob_uncal"].ravel())
            calib["terramind_ensemble_uncal"][1].append(gt.ravel())
            ctx = o["terramind_ensemble"]
            for vm, pool in verify_methods.items():
                ver, pol = fitted[pool][0], fitted[pool][1]
                cfg = PolicyConfig(tau_supported=pol["tau_supported"], tau_reject=pol["tau_reject"])
                lab, n, feats, truth, mb, ma = objects_for(ctx, det_thr, gt, POOLS[pool])
                vp = ver.predict_proba(feats)
                dec = verify_objects(lab, feats, vp, ctx, cfg, mb, ma)
                accepted = np.array([d["status"] in ("supported", "corroborated") for d in dec], bool)
                acc_ids = [f["label"] for f, ac in zip(feats, accepted) if ac]
                acc_lab = np.where(np.isin(lab, acc_ids), lab, 0)
                det, gn = gt_recall(acc_lab, gt)
                cpx = confusion(acc_lab > 0, gt)
                rej = [d["status"] in ("likely_false_positive", "contradicted") for d in dec]
                units[vm].append(
                    {
                        "city": p.name,
                        **cpx,
                        "obj": int(accepted.sum()),
                        "obj_tp": int((accepted & truth).sum()),
                        "gt_det": det,
                        "gt_n": gn,
                        "km2": gt.size * PIX_KM2,
                        "abstained": sum(d["status"] == "insufficient_evidence" for d in dec),
                        "rejected": sum(rej),
                        "rejected_true": int(sum(t for r_, t in zip(rej, truth) if r_)),
                        "abstained_true": int(
                            sum(t for d, t in zip(dec, truth) if d["status"] == "insufficient_evidence")
                        ),
                        "candidates": int(n),
                        "candidates_cva_only": int(sum(f["cva_only"] for f in feats)),
                        "claimed_cva_only": int(sum(f["cva_only"] for f, ac in zip(feats, accepted) if ac)),
                    }
                )
                secs[vm] += ctx["seconds"]
                obj_conf[vm]["verifier"] += list(vp)
                obj_conf[vm]["p_mean"] += [f["p_mean"] for f in feats]
                obj_conf[vm]["truth"] += list(truth)
                obj_conf[vm]["city"] += [p.name] * len(truth)
                for f, v, t, d in zip(feats, vp, truth, dec):
                    obj_rows.append(
                        {
                            "condition": cond,
                            "pool": pool,
                            "city": p.name,
                            "label": f["label"],
                            "area_px": f["area_px"],
                            "cva_only": int(f["cva_only"]),
                            "p_mean": round(f["p_mean"], 4),
                            "verifier_p": round(float(v), 4),
                            "truth": int(t),
                            "status": d["status"],
                            "evidence_quality": d["eq"],
                            "evidence_level": d["level"],
                            "category": d["category"],
                            "alternatives": "|".join(d["alts"]),
                            "cloud_frac": round(f["cloud_frac"], 3),
                            "edge_frac": round(f["edge_frac"], 3),
                            "compactness": round(f["compactness"], 3),
                            "mi_mean": round(f["mi_mean"], 5),
                        }
                    )
            print(f"[{cond}] {p.name} done", flush=True)
        total_km2 = sum(u["km2"] for u in units["cva_otsu"])
        for name, us in units.items():
            row = summarise(name, cond, us, a.boot)
            row["seconds_per_km2"] = round(secs[name] / total_km2, 4) if secs[name] else None
            row["threshold"] = None if name == "cva_otsu" else (det_thr if name in verify_methods else thr[name][0])
            if name in calib:
                pr = np.concatenate(calib[name][0])
                yy = np.concatenate(calib[name][1])
                row.update(pixel_ece=ece(pr, yy), pixel_brier=brier(pr, yy), pixel_nll=nll(pr, yy))
                row.update(pixel_aurc=_pixel_aurc(pr, yy, row["threshold"]))
            if name == "terramind_ensemble":
                pr = np.concatenate(calib["terramind_ensemble_uncal"][0])
                yy = np.concatenate(calib["terramind_ensemble_uncal"][1])
                row.update(pixel_ece_uncalibrated=ece(pr, yy), pixel_nll_uncalibrated=nll(pr, yy))
            if name in verify_methods:
                t = np.array(obj_conf[name]["truth"], bool)
                v = np.array(obj_conf[name]["verifier"])
                pm = np.array(obj_conf[name]["p_mean"])
                row.update(
                    object_ece_verifier=ece(v, t, 10),
                    object_ece_pmean=ece(pm, t, 10),
                    object_brier_verifier=brier(v, t),
                    object_brier_pmean=brier(pm, t),
                    object_aurc_verifier=risk_coverage(t, v)[2],
                    object_aurc_pmean=risk_coverage(t, pm)[2],
                    object_auc_verifier=_auc(v, t),
                    object_auc_pmean=_auc(pm, t),
                    object_auc_verifier_city_mean=_city_mean_auc(v, t, obj_conf[name]["city"]),
                    object_auc_pmean_city_mean=_city_mean_auc(pm, t, obj_conf[name]["city"]),
                )
                for key in (
                    "abstained",
                    "rejected",
                    "rejected_true",
                    "abstained_true",
                    "candidates",
                    "candidates_cva_only",
                    "claimed_cva_only",
                ):
                    row[key] = int(sum(u[key] for u in us))
            rows.append(row)
            per_city[f"{cond}/{name}"] = us
        print(f"== {cond} ==", flush=True)
        for r in rows:
            if r["condition"] == cond:
                print(
                    f"  {r['method']:26s} F1={r['pixel_f1']:.3f} objP={r['object_precision']:.3f} "
                    f"gtRec={r['gt_object_recall']:.3f} FP/km2={r['fp_objects_per_km2']:.2f}",
                    flush=True,
                )

    # ---------------- 3. write
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("condition", "method"), k))
    with open(out_dir / "benchmark_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    with open(out_dir / "benchmark_objects.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(obj_rows[0]))
        w.writeheader()
        w.writerows(obj_rows)
    meta = {
        "created": datetime.now(UTC).isoformat(),
        "val_cities": [p.name for p in val],
        "protocol": "cv" if a.cv_dir else "val3",
        "test_cities": [p.name for p in test],
        "val_thresholds": thr,
        "detection_threshold": det_thr,
        "policy": policy,
        "policies_by_pool": {k: v[1] for k, v in fitted.items()},
        "candidate_pool": chosen,
        "detector": detector,
        "detector_selection_val": det_scores,
        "object_truth_overlap": OVERLAP,
        "min_object_pixels": MIN_PX,
        "ensemble": {
            "name": R.ens.name,
            "version_id": R.ens.version_id,
            "temperature": R.ens.temperature,
            "bias": R.ens.bias,
            "members": len(R.ens.members),
        },
        "verifier_sha256": sha256_file(vdir / "verifier.json"),
        "torch_threads": a.threads,
        "data_manifest_sha256": sha256_file(pathlib.Path(a.data) / "manifest.json"),
    }
    (out_dir / "benchmark_results.json").write_text(
        json.dumps({"meta": meta, "results": rows, "per_city": per_city}, indent=1, default=float)
    )
    card_p = models_dir / detector / "card.json"
    card = json.loads(card_p.read_text())
    clean = {
        r["method"]: {
            k: r[k]
            for k in (
                "pixel_f1",
                "pixel_f1_ci95",
                "object_precision",
                "fp_objects_per_km2",
                "gt_object_recall",
                "pixel_ece",
            )
            if k in r
        }
        for r in rows
        if r["condition"] == "none" and r["method"].startswith("terramind")
    }
    card["test_metrics"] = {
        "dataset": "OSCD test split (10 cities)",
        "source": "research/benchmark_results.csv",
        **clean,
    }
    card_p.write_text(json.dumps(card, indent=2))
    print("wrote results", flush=True)


def summarise(name, cond, us, n_boot):
    c = sum_confusions(us)
    m = prf(c)
    km2 = sum(u["km2"] for u in us)
    obj, tp = sum(u["obj"] for u in us), sum(u["obj_tp"] for u in us)
    f1 = lambda xs: prf(sum_confusions(xs))["f1"]
    fpk = lambda xs: sum(u["obj"] - u["obj_tp"] for u in xs) / sum(u["km2"] for u in xs)
    return {
        "condition": cond,
        "method": name,
        "pixel_precision": m["precision"],
        "pixel_recall": m["recall"],
        "pixel_f1": m["f1"],
        "pixel_iou": m["iou"],
        "pixel_f1_ci95": list(bootstrap_ci(us, f1, n_boot)),
        "objects": obj,
        "object_precision": tp / obj if obj else 0.0,
        "fp_objects_per_km2": (obj - tp) / km2,
        "fp_objects_per_km2_ci95": list(bootstrap_ci(us, fpk, n_boot)),
        "gt_object_recall": sum(u["gt_det"] for u in us) / max(sum(u["gt_n"] for u in us), 1),
        "test_area_km2": km2,
    }


def _auc(score, y):
    y = np.asarray(y, bool)
    s = np.asarray(score, float)
    if y.all() or (~y).all():
        return None
    from scipy.stats import rankdata

    r = rankdata(s)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def _city_mean_auc(score, y, city):
    """Mean of per-city AUCs (cities where both classes occur): ranking quality within a scene."""
    city = np.asarray(city)
    vals = [_auc(np.asarray(score)[city == c], np.asarray(y)[city == c]) for c in sorted(set(city))]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _pixel_aurc(prob, y, thr, n=400_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(prob.size, size=min(n, prob.size), replace=False)
    p, yy = prob[idx], y[idx]
    t = 0.5 if thr is None else thr
    correct = (p >= t) == yy
    conf = np.where(p >= t, p, 1 - p)
    return risk_coverage(correct, conf)[2]


if __name__ == "__main__":
    main()
