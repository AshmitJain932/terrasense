"""Object-level verification: per-object features and a calibrated object verifier.

The verifier answers: "given what the change model produced for this object and its context, what is the
probability that this object is a real change?". It is a small logistic regression trained on objects from
*validation* cities only, so its probabilities are fit on data the change model never trained on.

Design (DECISIONS.md D16): an 18-feature verifier did not transfer between the 3 validation cities (leave-one-city-
out AUC below 0.5) and inverted under cloud. The current verifier uses 4 interpretable features
(VERIFIER_FEATURES), sign constraints from physical prior knowledge (more model confidence never lowers the
probability; more cloud never raises it), and sample weights that give every city and imaging condition equal
influence. All 18 features are still computed and stored with each observation for analysis.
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
    # context features (added with the cloud-augmented verifier, DECISIONS.md D16)
    "cloud_frac",  # share of the object flagged cloud or shadow in either date
    "p_mean_x_cloud",  # lets the model learn that confidence means less under cloud
    "cva_rel",  # mean CVA magnitude / CVA Otsu threshold
    "cva_only",  # 1 = proposed by the classical detector only, not by the change model
]


# Features used by the verifier, and the sign each coefficient is constrained to (+1 >= 0, -1 <= 0, 0 free).
VERIFIER_FEATURES = ["p_mean", "log_area", "cloud_frac", "p_mean_x_cloud"]
SIGNS = {"p_mean": 1, "cloud_frac": -1, "p_mean_x_cloud": -1, "cva_rel": 1}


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
    cloud: np.ndarray | None = None,
    cva_rel: np.ndarray | None = None,
    cva_only: np.ndarray | None = None,
) -> list[dict]:
    """Compute FEATURES (+ a few descriptive values) for objects 1..n.

    ``cloud``: bool map of cloud/shadow in either date; ``cva_rel``: CVA magnitude / Otsu threshold;
    ``cva_only``: per-object flag from :func:`terramind.ai.change.candidate_objects`. Missing inputs give 0.
    """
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
    cloud_frac = ndimage.mean(cloud.astype(float), labels, ids) if cloud is not None else np.zeros(n)
    cva_m = ndimage.mean(cva_rel, labels, ids) if cva_rel is not None else np.zeros(n)
    only = np.asarray(cva_only, bool) if cva_only is not None else np.zeros(n, bool)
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
                "cloud_frac": float(cloud_frac[i]),
                "p_mean_x_cloud": float(p_mean[i] * cloud_frac[i]),
                "cva_rel": float(cva_m[i]),
                "cva_only": float(only[i]),
            }
        )
    return out


class ObjectVerifier:
    """Standardised, sign-constrained logistic regression. Parameters are stored as plain JSON (auditable)."""

    def __init__(self, mean, scale, coef, intercept, meta=None, features=None):
        self.features = list(features or VERIFIER_FEATURES)
        self.mean = np.asarray(mean, float)
        self.scale = np.asarray(scale, float)
        self.coef = np.asarray(coef, float)
        self.intercept = float(intercept)
        self.meta = meta or {}

    def predict_proba(self, feats: list[dict]) -> np.ndarray:
        if not feats:
            return np.zeros(0)
        X = np.array([[f[k] for k in self.features] for f in feats], float)
        z = ((X - self.mean) / self.scale) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))

    @classmethod
    def fit(
        cls,
        feats: list[dict],
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        features: list[str] | None = None,
        l2: float = 0.01,
        meta=None,
    ) -> ObjectVerifier:
        """Weighted L2-regularised logistic regression with the coefficient signs in SIGNS (L-BFGS-B)."""
        from scipy.optimize import minimize

        features = list(features or VERIFIER_FEATURES)
        X = np.array([[f[k] for k in features] for f in feats], float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        w = w / w.sum()
        mu, sc = X.mean(0), X.std(0) + 1e-9
        Z = (X - mu) / sc

        def obj(t):
            z = Z @ t[:-1] + t[-1]
            r = w * (1 / (1 + np.exp(-z)) - y)
            loss = (w * (np.logaddexp(0, z) - y * z)).sum() + 0.5 * l2 * (t[:-1] ** 2).sum()
            return loss, np.r_[Z.T @ r + l2 * t[:-1], r.sum()]

        sign = [SIGNS.get(k, 0) for k in features]
        bounds = [(0, None) if s > 0 else (None, 0) if s < 0 else (None, None) for s in sign] + [(None, None)]
        t = minimize(obj, np.zeros(len(features) + 1), jac=True, method="L-BFGS-B", bounds=bounds).x
        return cls(mu, sc, t[:-1], t[-1], meta, features)

    def to_json(self) -> dict:
        return {
            "features": self.features,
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
        unknown = set(d["features"]) - set(FEATURES)
        if unknown:
            raise ValueError(f"verifier uses features this code version does not compute: {sorted(unknown)}")
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"], d.get("meta"), d["features"])
