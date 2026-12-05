"""Evaluation metrics: segmentation, calibration, selective prediction and object-level change metrics."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def confusion(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray | None = None) -> dict[str, int]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if valid is not None:
        pred, gt = pred[valid], gt[valid]
    return {
        "tp": int((pred & gt).sum()),
        "fp": int((pred & ~gt).sum()),
        "fn": int((~pred & gt).sum()),
        "tn": int((~pred & ~gt).sum()),
    }


def prf(c: dict[str, int]) -> dict[str, float]:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": p, "recall": r, "f1": f1, "iou": iou}


def sum_confusions(cs):
    out = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for c in cs:
        for k in out:
            out[k] += c[k]
    return out


def ece(prob: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error for binary probabilities (equal-width bins on P(change))."""
    prob = prob.ravel()
    y = y.ravel().astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(prob, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for k in range(n_bins):
        m = idx == k
        if m.any():
            e += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(e)


def brier(prob, y) -> float:
    return float(np.mean((prob.ravel() - y.ravel().astype(float)) ** 2))


def nll(prob, y) -> float:
    p = np.clip(prob.ravel(), 1e-7, 1 - 1e-7)
    y = y.ravel().astype(float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def risk_coverage(correct: np.ndarray, confidence: np.ndarray):
    """Selective-prediction risk/coverage curve. Returns (coverage, risk, aurc)."""
    order = np.argsort(-confidence, kind="stable")
    c = correct[order].astype(float)
    n = len(c)
    cov = np.arange(1, n + 1) / n
    risk = 1 - np.cumsum(c) / np.arange(1, n + 1)
    return cov, risk, float(np.trapezoid(risk, cov)) if n > 1 else float(risk.mean())


def risk_at_coverage(correct, confidence, target_cov: float) -> float:
    cov, risk, _ = risk_coverage(correct, confidence)
    k = max(int(np.ceil(target_cov * len(cov))) - 1, 0)
    return float(risk[k])


def label_objects(mask: np.ndarray, min_pixels: int = 1):
    lab, n = ndimage.label(mask.astype(bool), structure=np.ones((3, 3)))
    if min_pixels > 1 and n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = sizes >= min_pixels
        lab = np.where(keep[lab], lab, 0)
        lab, n = ndimage.label(lab > 0, structure=np.ones((3, 3)))
    return lab, n


def object_truth(lab: np.ndarray, n: int, gt: np.ndarray, min_overlap: float = 0.1) -> np.ndarray:
    """For each predicted object (1..n): True if >= min_overlap of its pixels are ground-truth change."""
    if n == 0:
        return np.zeros(0, bool)
    frac = ndimage.mean(gt.astype(float), lab, index=np.arange(1, n + 1))
    return np.asarray(frac) >= min_overlap


def object_metrics(pred_mask, gt, pixel_area_m2: float = 100.0, min_pixels: int = 4, min_overlap: float = 0.1):
    """Object-level detection metrics. Returns dict incl. false-positive objects per km^2."""
    lab, n = label_objects(pred_mask, min_pixels)
    truth = object_truth(lab, n, gt, min_overlap)
    glab, gn = label_objects(gt, 1)
    if gn:
        hit = ndimage.maximum((lab > 0).astype(float), glab, index=np.arange(1, gn + 1))
        detected = int((np.asarray(hit) > 0).sum())
    else:
        detected = 0
    area_km2 = gt.size * pixel_area_m2 / 1e6
    fp = int((~truth).sum())
    return {
        "pred_objects": int(n),
        "tp_objects": int(truth.sum()),
        "fp_objects": fp,
        "gt_objects": int(gn),
        "gt_detected": detected,
        "object_precision": float(truth.mean()) if n else 0.0,
        "object_recall": detected / gn if gn else 0.0,
        "fp_per_km2": fp / area_km2,
        "area_km2": area_km2,
    }


def bootstrap_ci(values_per_unit: list[dict], stat_fn, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap over evaluation units (cities/chips). stat_fn maps a list of units -> scalar."""
    rng = np.random.default_rng(seed)
    n = len(values_per_unit)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats.append(stat_fn([values_per_unit[i] for i in idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def otsu_threshold(x: np.ndarray, bins: int = 256) -> float:
    x = x[np.isfinite(x)].ravel()
    hist, edges = np.histogram(x, bins=bins)
    hist = hist.astype(float)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1e-12)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1e-12)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])
