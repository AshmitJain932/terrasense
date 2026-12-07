"""Render research/benchmark_results.json into markdown tables (no number is typed by hand).

python research/experiments/make_report_tables.py > research/benchmark_tables.md
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
NAMES = {
    "cva_otsu": "CVA + Otsu (classical)",
    "fc_ef": "FC-EF (open-source baseline arch.)",
    "bit_lite": "BIT-lite (transformer, research)",
    "fc_siam_diff_single": "FC-Siam-diff, 1 member",
    "fc_siam_diff_ens": "FC-Siam-diff ensemble ×5 (previous detector)",
    "siam_resnet18_ssl4eo_ens": "Siam-ResNet18, SSL4EO-pretrained, ensemble ×3",
    "siam_resnet18_scratch": "Siam-ResNet18, no pretraining, 1 member (ablation)",
    "siam_resnet50_ssl4eo_ens": "Siam-ResNet50, SSL4EO-pretrained, ensemble",
    "siam_resnet50_ssl4eo_extra": "Siam-ResNet50, SSL4EO-pretrained, + extra training data",
    "siam_resnet18_ssl4eo_obt": "Siam-ResNet18, SSL4EO-pretrained, + Open Buildings Temporal areas",
    "terramind_ensemble": "TerraMind detector ensemble (calibrated; see detector line)",
    "terramind_verify": "**TerraMind Verify**, model candidates",
    "terramind_verify_cva": "**TerraMind Verify**, model + CVA candidates",
}


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def ci(v, d=3):
    return "" if not v else f" [{v[0]:.{d}f}, {v[1]:.{d}f}]"


def main(path=ROOT / "research" / "benchmark_results.json"):
    d = json.loads(pathlib.Path(path).read_text())
    rows, meta, per_city = d["results"], d["meta"], d["per_city"]
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    out = []
    p = out.append
    p(f"_Generated from `{pathlib.Path(path).name}` (created {meta['created'][:19]}Z)._\n")
    cv = meta.get("protocol") == "cv"
    if meta.get("detector") and cv:
        d = meta["detector_selection_val"]
        p(
            f"Detector: `{meta['detector']}`, fixed by the cross-validation protocol ({d['protocol']}; Platt T, b = "
            f"{d['platt'][0]:.3f}, {d['platt'][1]:.3f} on out-of-fold predictions). Product candidate pool: "
            f"`{meta.get('candidate_pool')}`.\n"
        )
    elif meta.get("detector"):
        sel = ", ".join(f"{k} {v['val_pixel_f1']:.3f}" for k, v in meta.get("detector_selection_val", {}).items())
        p(
            f"Detector: `{meta['detector']}` (validation pixel F1: {sel}). Product candidate pool: "
            f"`{meta.get('candidate_pool')}`.\n"
        )
    fit = "Fitted on out-of-fold predictions for" if cv else "Validation cities:"
    p(
        f"{fit} {', '.join(meta['val_cities'])}. Test cities: {len(meta['test_cities'])}. "
        f"Detection threshold {meta['detection_threshold']}; policy tau_supported {meta['policy']['tau_supported']}, "
        f"tau_reject {meta['policy']['tau_reject']}; object match IoU-overlap >= {meta['object_truth_overlap']}; "
        f"min object {meta['min_object_pixels']} px.\n"
    )

    p("### Table 1 - clean test imagery (condition `none`)\n")
    p(
        "| Method | Pixel P | Pixel R | Pixel F1 [95% CI] | IoU | Objects | Object precision | "
        "FP objects / km² [95% CI] | GT objects found | s / km² |"
    )
    p("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["condition"] != "none":
            continue
        p(
            f"| {NAMES.get(r['method'], r['method'])} | {f(r['pixel_precision'])} | {f(r['pixel_recall'])} | "
            f"{f(r['pixel_f1'])}{ci(r.get('pixel_f1_ci95'))} | {f(r['pixel_iou'])} | {r['objects']} | "
            f"{f(r['object_precision'])} | {f(r['fp_objects_per_km2'], 2)}{ci(r.get('fp_objects_per_km2_ci95'), 2)} | "
            f"{f(r['gt_object_recall'])} | {f(r.get('seconds_per_km2'), 2)} |"
        )

    p("\n### Table 2 - robustness to degraded inputs\n")
    p("Pixel F1 / object precision / FP objects per km² / GT objects found.\n")
    methods = [m for m in NAMES if any(r["method"] == m for r in rows)]
    methods += sorted({r["method"] for r in rows} - set(methods))
    p("| Method | " + " | ".join(f"`{c}`" for c in conds) + " |")
    p("|---|" + "---|" * len(conds))
    for m in methods:
        cells = []
        for c in conds:
            r = next((x for x in rows if x["condition"] == c and x["method"] == m), None)
            cells.append(
                "–"
                if r is None
                else f"{f(r['pixel_f1'])} / {f(r['object_precision'])} / {f(r['fp_objects_per_km2'], 2)} / "
                f"{f(r['gt_object_recall'])}"
            )
        p(f"| {NAMES.get(m, m)} | " + " | ".join(cells) + " |")

    p("\n### Table 3 - calibration and selective prediction (condition `none`)\n")
    p("| Method | Pixel ECE | Pixel Brier | Pixel NLL | Pixel AURC |")
    p("|---|---|---|---|---|")
    for r in rows:
        if r["condition"] == "none" and "pixel_ece" in r:
            p(
                f"| {NAMES.get(r['method'], r['method'])} | {f(r['pixel_ece'], 4)} | {f(r['pixel_brier'], 4)} | "
                f"{f(r['pixel_nll'], 4)} | {f(r.get('pixel_aurc'), 4)} |"
            )
    ens = next((r for r in rows if r["condition"] == "none" and r["method"] == "terramind_ensemble"), None)
    if ens and "pixel_ece_uncalibrated" in ens:
        p(
            f"| ensemble before Platt scaling | {f(ens['pixel_ece_uncalibrated'], 4)} | – | "
            f"{f(ens['pixel_nll_uncalibrated'], 4)} | – |"
        )
    p("\nObject-level confidence (TerraMind Verify candidates): verifier vs mean pixel probability.\n")
    p(
        "| Method | Condition | ECE verifier | ECE p_mean | Brier verifier | Brier p_mean | AUC verifier | AUC p_mean "
        "| per-city AUC verifier | per-city AUC p_mean |"
    )
    p("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["method"].startswith("terramind_verify") and "object_ece_verifier" in r:
            p(
                f"| {r['method']} | `{r['condition']}` | {f(r['object_ece_verifier'])} | {f(r['object_ece_pmean'])} | "
                f"{f(r['object_brier_verifier'])} | {f(r['object_brier_pmean'])} | {f(r['object_auc_verifier'])} | "
                f"{f(r['object_auc_pmean'])} | {f(r.get('object_auc_verifier_city_mean'))} | "
                f"{f(r.get('object_auc_pmean_city_mean'))} |"
            )

    p("\n### Table 4 - what the policy did with the candidates\n")
    p(
        "| Method | Condition | Candidates (CVA-only) | Claimed (CVA-only) | Abstained | of which true | Rejected | "
        "of which true |"
    )
    p("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["method"].startswith("terramind_verify") and "candidates" in r:
            claimed = r["candidates"] - r["abstained"] - r["rejected"]
            p(
                f"| {r['method']} | `{r['condition']}` | {r['candidates']} ({r.get('candidates_cva_only', 0)}) | "
                f"{claimed} ({r.get('claimed_cva_only', 0)}) | {r['abstained']} | {r['abstained_true']} | "
                f"{r['rejected']} | {r['rejected_true']} |"
            )

    p("\n### Table 5 - per test city (condition `none`): pixel F1 / FP objects per km²\n")
    show = [
        m
        for m in ("cva_otsu", "fc_siam_diff_ens", "terramind_ensemble", "terramind_verify", "terramind_verify_cva")
        if f"none/{m}" in per_city
    ]
    p("| City | km² | GT objects | " + " | ".join(NAMES.get(m, m).replace("**", "") for m in show) + " |")
    p("|---|---|---|" + "---|" * len(show))
    cities = [u["city"] for u in per_city[f"none/{show[0]}"]]
    for i, city in enumerate(cities):
        cells = []
        for m in show:
            u = per_city[f"none/{m}"][i]
            f1 = 2 * u["tp"] / max(2 * u["tp"] + u["fp"] + u["fn"], 1)
            fpk = (u["obj"] - u["obj_tp"]) / u["km2"]
            cells.append(f"{f1:.3f} / {fpk:.2f}")
        u0 = per_city[f"none/{show[0]}"][i]
        p(f"| {city} | {u0['km2']:.1f} | {u0['gt_n']} | " + " | ".join(cells) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
