"""Model loading and tiled inference. Used identically by the benchmark scripts and the production pipeline."""

from __future__ import annotations

import hashlib
import json
import pathlib
from dataclasses import dataclass, field

import numpy as np
import torch

from .models import build_model


def sliding_logits(
    model: torch.nn.Module, a: np.ndarray, b: np.ndarray, tile: int = 256, overlap: int = 32
) -> np.ndarray:
    """Run a change model over a full image with overlapping tiles and cosine blending. Returns (H, W) logits."""
    model.eval()
    dev = next(model.parameters()).device
    C, H, W = a.shape
    out = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    step = tile - overlap
    th, tw = min(tile, H), min(tile, W)
    win = np.outer(np.hanning(th + 2)[1:-1], np.hanning(tw + 2)[1:-1]).astype(np.float32) + 1e-3
    ys = list(range(0, max(H - th, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - tw, 0) + 1, step)) or [0]
    if ys[-1] != H - th:
        ys.append(H - th)
    if xs[-1] != W - tw:
        xs.append(W - tw)
    with torch.no_grad():
        for y in ys:
            for x in xs:
                ta = torch.from_numpy(np.ascontiguousarray(a[:, y : y + th, x : x + tw]))[None].to(dev)
                tb = torch.from_numpy(np.ascontiguousarray(b[:, y : y + th, x : x + tw]))[None].to(dev)
                lg = model(ta, tb)[0, 0].float().cpu().numpy()
                out[y : y + th, x : x + tw] += lg * win
                wsum[y : y + th, x : x + tw] += win
    return out / wsum


def sha256_file(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ChangeEnsemble:
    """A deep ensemble of change models plus its post-hoc temperature (fit on validation cities)."""

    name: str
    arch: str
    bands: list[str]
    members: list[torch.nn.Module]
    temperature: float = 1.0
    bias: float = 0.0
    member_hashes: list[str] = field(default_factory=list)
    card: dict = field(default_factory=dict)

    @property
    def version_id(self) -> str:
        return hashlib.sha256(
            ("|".join(self.member_hashes) + f"|T={self.temperature:.6f}|b={self.bias:.6f}").encode()
        ).hexdigest()[:16]

    def predict(self, a_norm: np.ndarray, b_norm: np.ndarray) -> dict[str, np.ndarray]:
        """Return calibrated mean probability, raw member probabilities summary and uncertainty maps.

        * prob            - mean over members of sigmoid(logit / T + b)  (Platt-style, fit on validation)   (predictive probability)
        * member_std      - std of member probabilities                 (disagreement)
        * mutual_info     - H[mean p] - mean H[p_i]                     (epistemic uncertainty, nats)
        * entropy         - H[mean p]                                   (total predictive uncertainty)
        """
        probs = []
        for m in self.members:
            lg = sliding_logits(m, a_norm, b_norm)
            probs.append(1.0 / (1.0 + np.exp(-(lg / self.temperature + self.bias))))
        P = np.stack(probs)
        p = P.mean(0)
        H = _binary_entropy(p)
        mi = H - _binary_entropy(P).mean(0)
        return {
            "prob": p.astype(np.float32),
            "member_std": P.std(0).astype(np.float32),
            "mutual_info": np.clip(mi, 0, None).astype(np.float32),
            "entropy": H.astype(np.float32),
        }


def _binary_entropy(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def load_ensemble(model_dir: str | pathlib.Path, device: str = "cpu") -> ChangeEnsemble:
    """Load an ensemble from a directory containing card.json and member_*.pt weights (onto ``device``)."""
    model_dir = pathlib.Path(model_dir)
    card = json.loads((model_dir / "card.json").read_text())
    members, hashes = [], []
    for fn in card["members"]:
        p = model_dir / fn
        hashes.append(sha256_file(p))
        m = build_model(card["arch"], len(card["bands"]))
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        m.to(device).eval()
        members.append(m)
    exp = card.get("member_sha256")
    if exp and exp != hashes:
        raise RuntimeError(f"model weights in {model_dir} do not match card hashes (tampered or corrupted)")
    return ChangeEnsemble(
        card["name"],
        card["arch"],
        card["bands"],
        members,
        float(card.get("temperature", 1.0)),
        float(card.get("bias", 0.0)),
        hashes,
        card,
    )
