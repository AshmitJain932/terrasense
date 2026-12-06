"""Break down TerraMind Verify errors from research/benchmark_objects.csv into markdown tables.

python research/experiments/error_breakdown.py > research/error_tables.md
"""

from __future__ import annotations

import csv
import pathlib
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
CLAIM = {"supported", "corroborated"}
ABSTAIN = {"insufficient_evidence"}
REJECT = {"likely_false_positive", "contradicted"}


def size_bin(px: float) -> str:
    return (
        "6-19 px (<0.2 ha)"
        if px < 20
        else "20-99 px"
        if px < 100
        else "100-499 px"
        if px < 500
        else ">=500 px (>=5 ha)"
    )


def main(path=ROOT / "research" / "benchmark_objects.csv"):
    import json

    rows = list(csv.DictReader(open(path)))
    # Only the product's candidate pool (chosen on validation); the file holds both pools.
    meta = json.loads((pathlib.Path(path).parent / "benchmark_results.json").read_text())["meta"]  # same run
    pool = meta.get("candidate_pool")
    if pool and rows and "pool" in rows[0]:
        rows = [r for r in rows if r["pool"] == pool]
    for r in rows:
        r["truth"] = int(r["truth"])
        r["area_px"] = float(r["area_px"])
        r["group"] = "claim" if r["status"] in CLAIM else "abstain" if r["status"] in ABSTAIN else "reject"
    out = []
    p = out.append
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    p(f"_Generated from `{pathlib.Path(path).name}` ({len(rows)} candidate objects, product pool `{pool}`)._\n")

    p("### E1 - decision vs truth, per condition\n")
    p(
        "| Condition | Claimed true | Claimed false | Abstained true | Abstained false | Rejected true | Rejected false |"
    )
    p("|---|---|---|---|---|---|---|")
    for c in conds:
        k = Counter((r["group"], r["truth"]) for r in rows if r["condition"] == c)
        p(
            f"| `{c}` | {k['claim', 1]} | {k['claim', 0]} | {k['abstain', 1]} | {k['abstain', 0]} | "
            f"{k['reject', 1]} | {k['reject', 0]} |"
        )

    p("\n### E2 - claim precision by object size (condition `none`)\n")
    p("| Size | Candidates | Share true | Claimed | Claim precision | Abstained | Rejected |")
    p("|---|---|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rows:
        if r["condition"] == "none":
            by[size_bin(r["area_px"])].append(r)
    for b in ("6-19 px (<0.2 ha)", "20-99 px", "100-499 px", ">=500 px (>=5 ha)"):
        rs = by.get(b, [])
        if not rs:
            continue
        cl = [r for r in rs if r["group"] == "claim"]
        prec = sum(r["truth"] for r in cl) / len(cl) if cl else float("nan")
        p(
            f"| {b} | {len(rs)} | {sum(r['truth'] for r in rs) / len(rs):.2f} | {len(cl)} | {prec:.2f} | "
            f"{sum(r['group'] == 'abstain' for r in rs)} | {sum(r['group'] == 'reject' for r in rs)} |"
        )

    p("\n### E3 - claim precision by change category (condition `none`)\n")
    p("| Category | Candidates | Claimed | Claim precision |")
    p("|---|---|---|---|")
    by = defaultdict(list)
    for r in rows:
        if r["condition"] == "none":
            by[r["category"]].append(r)
    for cat, rs in sorted(by.items(), key=lambda x: -len(x[1])):
        cl = [r for r in rs if r["group"] == "claim"]
        prec = f"{sum(r['truth'] for r in cl) / len(cl):.2f}" if cl else "–"
        p(f"| {cat} | {len(rs)} | {len(cl)} | {prec} |")

    p("\n### E4 - alternative explanations raised, and how often the object was really a change\n")
    p("| Condition | Alternative | Objects flagged | Share true change |")
    p("|---|---|---|---|")
    for c in conds:
        k = defaultdict(list)
        for r in rows:
            if r["condition"] != c:
                continue
            for a in filter(None, r["alternatives"].split("|")):
                k[a].append(r["truth"])
        for a, t in sorted(k.items(), key=lambda x: -len(x[1])):
            p(f"| `{c}` | {a} | {len(t)} | {sum(t) / len(t):.2f} |")

    p("\n### E5 - evidence level of abstained TRUE changes (recall lost to abstention)\n")
    p("| Condition | high | medium | low | unusable |")
    p("|---|---|---|---|---|")
    for c in conds:
        k = Counter(r["evidence_level"] for r in rows if r["condition"] == c and r["group"] == "abstain" and r["truth"])
        p(f"| `{c}` | {k['high']} | {k['medium']} | {k['low']} | {k['unusable']} |")
    print("\n".join(out))


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
