"""Object-level verification: per-object features and a calibrated object verifier.

The verifier answers: "given what the change model produced for this object and its measured spectral
character, what is the probability that this object is a real change?". It is a small L2-regularised logistic
regression (few parameters, interpretable coefficients) trained on objects from *validation* cities only, so the
probabilities it emits have been fit on data the change model never trained on.
"""

from __future__ import annotations

import json
import pathlib

import cv2
import numpy as np
from scipy import ndimage

FEATURES = [
    "p_mean",
    "p_max",
    "p_q90",
    "mi_mean",
    "std_mean",
    "log_area",
    "compactness",
    "ring_contrast",
    "edge_frac",
    "abs_dNDVI",
    "abs_dNDBI",
    "abs_dMNDWI",
    "abs_dBRIGHT",
    "spec_mag",
]


def _edges(img_bright: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(img_bright).astype(np.float32)
    g = np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
    thr = np.percentile(g, 90) if g.size else 0
    return g > thr


def object_features(
    labels: np.ndarray,
    n: int,
    pred: dict[str, np.ndarray],
    idx_before: dict[str, np.ndarray],
    idx_after: dict[str, np.ndarray],
    a_norm: np.ndarray,
    b_norm: np.ndarray,
) -> list[dict]:
    """Compute FEATURES (+ a few descriptive values) for objects 1..n."""
    if n == 0:
        return []
    ids = np.arange(1, n + 1)
    p, mi, sd = pred["prob"], pred["mutual_info"], pred["member_std"]
    area = ndimage.sum(np.ones_like(p), labels, ids)
    p_mean = ndimage.mean(p, labels, ids)
    p_max = ndimage.maximum(p, labels, ids)
    mi_mean = ndimage.mean(mi, labels, ids)
    sd_mean = ndimage.mean(sd, labels, ids)
    # boundary pixel count -> compactness (4*pi*A / P^2, pixel approximation)
    er = ndimage.binary_erosion(labels > 0, structure=np.ones((3, 3)))
    boundary = (labels > 0) & ~er
    perim = ndimage.sum(boundary.astype(float), labels, ids)
    # 2-pixel ring around each object (approximate: dilation of all objects minus objects, labelled by nearest)
    dil = ndimage.grey_dilation(labels, size=(5, 5))
    ring = (dil > 0) & (labels == 0)
    ring_p = ndimage.mean(p, np.where(ring, dil, 0), ids)
    eb = _edges(idx_before["BRIGHT"]) & _edges(idx_after["BRIGHT"])
    edge_frac = ndimage.mean(eb.astype(float), labels, ids)
    d = {k: np.nan_to_num(idx_after[k] - idx_before[k]) for k in ("NDVI", "NDBI", "MNDWI", "BRIGHT")}
    dm = {k: ndimage.mean(v, labels, ids) for k, v in d.items()}
    spec = np.sqrt(((a_norm - b_norm) ** 2).sum(0))
    spec_mag = ndimage.mean(spec, labels, ids)
    out = []
    for i in range(n):
        lab_i = i + 1
        q90 = float(np.percentile(p[labels == lab_i], 90))
        out.append(
            {
                "label": lab_i,
                "area_px": float(area[i]),
                "p_mean": float(p_mean[i]),
                "p_max": float(p_max[i]),
                "p_q90": q90,
                "mi_mean": float(mi_mean[i]),
                "std_mean": float(sd_mean[i]),
                "log_area": float(np.log(area[i])),
                "compactness": float(min(4 * np.pi * area[i] / max(perim[i], 1) ** 2, 1.0)),
                "ring_contrast": float(p_mean[i] - (ring_p[i] if np.isfinite(ring_p[i]) else 0)),
                "edge_frac": float(edge_frac[i]),
                "dNDVI": float(dm["NDVI"][i]),
                "dNDBI": float(dm["NDBI"][i]),
                "dMNDWI": float(dm["MNDWI"][i]),
                "dBRIGHT": float(dm["BRIGHT"][i]),
                "abs_dNDVI": abs(float(dm["NDVI"][i])),
                "abs_dNDBI": abs(float(dm["NDBI"][i])),
                "abs_dMNDWI": abs(float(dm["MNDWI"][i])),
                "abs_dBRIGHT": abs(float(dm["BRIGHT"][i])),
                "spec_mag": float(spec_mag[i]),
            }
        )
    return out


class ObjectVerifier:
    """Standardised logistic regression over FEATURES. Parameters are stored as plain JSON (auditable)."""

    def __init__(self, mean, scale, coef, intercept, meta=None):
        self.mean = np.asarray(mean, float)
        self.scale = np.asarray(scale, float)
        self.coef = np.asarray(coef, float)
        self.intercept = float(intercept)
        self.meta = meta or {}

    def predict_proba(self, feats: list[dict]) -> np.ndarray:
        if not feats:
            return np.zeros(0)
        X = np.array([[f[k] for k in FEATURES] for f in feats], float)
        z = ((X - self.mean) / self.scale) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))

    @classmethod
    def fit(cls, feats: list[dict], y: np.ndarray, C: float = 0.5, meta=None) -> ObjectVerifier:
        from sklearn.linear_model import LogisticRegression

        X = np.array([[f[k] for k in FEATURES] for f in feats], float)
        mu, sc = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=C, max_iter=2000).fit((X - mu) / sc, y)
        return cls(mu, sc, lr.coef_[0], lr.intercept_[0], meta)

    def to_json(self) -> dict:
        return {
            "features": FEATURES,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "meta": self.meta,
        }

    def save(self, path: pathlib.Path):
        path.write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: pathlib.Path) -> ObjectVerifier:
        d = json.loads(path.read_text())
        if d["features"] != FEATURES:
            raise ValueError("verifier feature list does not match this code version")
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"], d.get("meta"))
