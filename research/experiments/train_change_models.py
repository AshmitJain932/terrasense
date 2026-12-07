"""Train optical change-detection models on OSCD (Sentinel-2, 10 bands) with a city-level split.

Split protocol (no geographic leakage):
  * 11 OSCD training cities  -> gradient updates
  * 3 OSCD training cities   -> validation (early stopping, calibration fitting)  [terramind.ai.data.OSCD_VAL_CITIES]
  * 10 OSCD test cities      -> never used here; evaluated only by run_benchmarks.py

Optional extra training data (--extra-data DIR ...): .npz files with image1, image2 (13 Sentinel-2 L1C bands in
OSCD order, uint16, same H x W) and mask (H x W, {0,1}). They are added to the training cities only; validation and
test stay OSCD, so benchmark numbers remain comparable.

Runs on CUDA when available (--device), with mixed precision there (--amp).

Cross-validation (research/experiments/run_benchmarks.py --cv-dir): --no-validation trains on every OSCD training
city except --exclude-cities for exactly --iters iterations (no early stopping, no calibration: the benchmark fits
Platt scaling on out-of-fold predictions). The excluded cities are never seen.

Example:
  python research/experiments/train_change_models.py --arch fc_siam_diff --seeds 0 1 2 3 4 --out models/s2_fcsiamdiff_ens
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from terramind.ai.data import (  # noqa: E402
    OSCD_INDEX,
    S2_MODEL_BANDS,
    ChangePair,
    load_oscd,
    normalise_pair,
    sample_patches,
    split_train_val,
)
from terramind.ai.inference import sha256_file, sliding_logits  # noqa: E402
from terramind.ai.metrics import confusion, prf, sum_confusions  # noqa: E402
from terramind.ai.models import build_model, count_params  # noqa: E402

PRETRAINED_SOURCES = {
    "siam_resnet18": ("SSL4EO-S12 ResNet-18 MoCo", "https://huggingface.co/torchgeo/resnet18_sentinel2_all_moco"),
    "siam_resnet50": ("SSL4EO-S12 ResNet-50 MoCo", "https://huggingface.co/torchgeo/resnet50_sentinel2_all_moco"),
}


def load_extra(dirs: list[str]) -> list[ChangePair]:
    """Load extra training pairs; reject anything that does not match the documented format."""
    pairs = []
    for d in dirs:
        files = sorted(pathlib.Path(d).glob("*.npz"))
        if not files:
            raise SystemExit(f"--extra-data {d}: no .npz files")
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                if not {"image1", "image2", "mask"} <= set(z.files):
                    raise SystemExit(f"{f}: needs image1, image2, mask")
                a, b, m = z["image1"], z["image2"], z["mask"]
            if a.ndim != 3 or a.shape[0] != 13 or a.shape != b.shape or m.shape != a.shape[1:]:
                raise SystemExit(
                    f"{f}: expected image1/image2 (13,H,W) and mask (H,W); got {a.shape} {b.shape} {m.shape}"
                )
            if min(m.shape) < 32 or not np.isin(m, (0, 1)).all():
                raise SystemExit(f"{f}: mask must be binary and at least 32 x 32")
            pairs.append(ChangePair(f"extra:{f.stem}", a[OSCD_INDEX], b[OSCD_INDEX], m.astype(np.uint8)))
    return pairs


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * y).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps
    return (1 - num / den).mean()


def evaluate(model, val_norm, val_pairs):
    cs, logits = [], []
    for (a, b), p in zip(val_norm, val_pairs):
        lg = sliding_logits(model, a, b)
        logits.append(lg)
        cs.append(confusion(lg > 0, p.mask))
    return prf(sum_confusions(cs)), logits


def train_one(
    arch,
    seed,
    train_pairs,
    train_norm,
    val_pairs,
    val_norm,
    iters,
    batch,
    patch,
    lr,
    log,
    pretrained=None,
    device="cpu",
    amp=False,
    enc_lr=0.1,
    weights=None,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(arch, len(S2_MODEL_BANDS))
    if pretrained:
        # Pretrained encoder: lower learning rate (enc_lr x) than the randomly initialised decoder.
        model.load_ssl4eo(pretrained, S2_MODEL_BANDS)
    model.to(device)
    if pretrained:
        enc = {id(q) for q in model.encoder_parameters()}
        groups = [
            {"params": [q for q in model.parameters() if id(q) in enc], "lr": lr * enc_lr},
            {"params": [q for q in model.parameters() if id(q) not in enc], "lr": lr},
        ]
        max_lr = [lr * enc_lr, lr]
    else:
        groups, max_lr = model.parameters(), lr
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=iters, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = (-1.0, None, 0)
    t0 = time.time()
    eval_every = max(iters // 10, 50)
    for it in range(1, iters + 1):
        model.train()
        A, B, M = sample_patches(train_pairs, batch, patch, rng, normed=train_norm, weights=weights)
        a, b, m = (torch.from_numpy(x).to(device, non_blocking=True) for x in (A, B, M))
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            lg = model(a, b)
        lg = lg.float()
        loss = F.binary_cross_entropy_with_logits(lg, m) + 0.5 * dice_loss(lg, m)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if not val_pairs:  # --no-validation: fixed iteration count, keep the final weights
            if it % eval_every == 0 or it == iters:
                log(f"  [{arch} seed={seed}] it={it} loss={loss.item():.4f} ({time.time() - t0:.0f}s)")
            if it == iters:
                best = (None, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, it)
            continue
        if it % eval_every == 0 or it == iters:
            met, _ = evaluate(model, val_norm, val_pairs)
            log(
                f"  [{arch} seed={seed}] it={it} loss={loss.item():.4f} val_f1={met['f1']:.4f} "
                f"({time.time() - t0:.0f}s)"
            )
            if met["f1"] > best[0]:
                best = (met["f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, it)
    model.load_state_dict(best[1])
    model.cpu()
    return model, {"seed": seed, "best_val_f1": best[0], "best_iter": best[2], "train_seconds": time.time() - t0}


def fit_platt(member_logits: list[list[np.ndarray]], val_pairs, max_pixels=400_000, seed=0):
    """Fit (T, b) minimising validation NLL of the ensemble mean probability mean_i sigmoid(l_i/T + b)."""
    rng = np.random.default_rng(seed)
    L = np.stack([np.concatenate([lg.ravel() for lg in ml]) for ml in member_logits])  # (K, N)
    y = np.concatenate([p.mask.ravel() for p in val_pairs]).astype(float)
    idx = rng.choice(y.size, size=min(max_pixels, y.size), replace=False)
    L, y = L[:, idx], y[idx]

    def obj(theta):
        T, b = np.exp(theta[0]), theta[1]
        p = (1 / (1 + np.exp(-(L / T + b)))).mean(0)
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    res = minimize(obj, x0=[0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 400})
    return float(np.exp(res.x[0])), float(res.x[1]), float(obj([0.0, 0.0])), float(res.fun)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--data", default=str(ROOT / "data_cache/oscd/npz"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pretrained", default=None, help="SSL4EO-S12 checkpoint matching --arch (siam_resnet18/50)")
    ap.add_argument("--encoder-lr", type=float, default=0.1, help="encoder learning-rate factor when --pretrained")
    ap.add_argument("--extra-data", nargs="*", default=[], help="directories of extra training .npz pairs")
    ap.add_argument(
        "--extra-share",
        type=float,
        default=None,
        help="fraction of training patches drawn from --extra-data (default: in proportion to area)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-validation", action="store_true", help="fixed --iters, no early stopping/calibration (CV)")
    ap.add_argument("--exclude-cities", nargs="*", default=[], help="training cities never used (CV held-out fold)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="mixed precision (CUDA only)")
    a = ap.parse_args()
    amp = (a.device.startswith("cuda")) if a.amp is None else (a.amp and a.device.startswith("cuda"))
    if a.pretrained and a.arch not in PRETRAINED_SOURCES:
        raise SystemExit(f"--pretrained is only supported for {sorted(PRETRAINED_SOURCES)}")
    torch.set_num_threads(a.threads)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train_log.txt", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    pairs = load_oscd(a.data, "train")
    unknown = set(a.exclude_cities) - {p.name for p in pairs}
    if unknown:
        raise SystemExit(f"--exclude-cities: unknown cities {sorted(unknown)}")
    if a.no_validation:
        tr = [p for p in pairs if p.name not in a.exclude_cities]
        va = []
    else:
        if a.exclude_cities:
            raise SystemExit("--exclude-cities requires --no-validation")
        tr, va = split_train_val(pairs)
    extra = load_extra(a.extra_data)
    tr_cities = [p.name for p in tr]
    weights = None
    if a.extra_share is not None:
        if not extra or not 0 < a.extra_share < 1:
            raise SystemExit("--extra-share needs --extra-data and a value between 0 and 1")
        area_o, area_e = sum(p.mask.size for p in tr), sum(p.mask.size for p in extra)
        weights = [p.mask.size / area_o * (1 - a.extra_share) for p in tr]
        weights += [p.mask.size / area_e * a.extra_share for p in extra]
    tr = tr + extra
    log(f"train cities={tr_cities} (+{len(extra)} extra pairs) val cities={[p.name for p in va]}")
    log(f"device={a.device} amp={amp}")
    tr_norm = [normalise_pair(p.image1, p.image2) for p in tr]
    va_norm = [normalise_pair(p.image1, p.image2) for p in va]
    members, stats, member_logits = [], [], []
    for s in a.seeds:
        m, st = train_one(
            a.arch,
            s,
            tr,
            tr_norm,
            va,
            va_norm,
            a.iters,
            a.batch,
            a.patch,
            a.lr,
            log,
            a.pretrained,
            a.device,
            amp,
            a.encoder_lr,
            weights,
        )
        fn = f"member_{s}.pt"
        torch.save(m.state_dict(), out / fn)
        if va:
            _, lgs = evaluate(m.to(a.device), va_norm, va)
            m.cpu()
            member_logits.append(lgs)
        members.append(fn)
        stats.append(st)
    if va:
        T, bias, nll0, nll1 = fit_platt(member_logits, va)
        log(f"Platt calibration on validation cities: T={T:.4f} b={bias:.4f} NLL {nll0:.4f} -> {nll1:.4f}")
    else:
        T, bias, nll0, nll1 = 1.0, 0.0, None, None
        log("no validation: uncalibrated (T=1, b=0); calibrate on out-of-fold predictions")
    card = {
        "name": out.name,
        "arch": a.arch,
        "bands": S2_MODEL_BANDS,
        "members": members,
        "member_sha256": [sha256_file(out / f) for f in members],
        "temperature": T,
        "bias": bias,
        "params_per_member": count_params(build_model(a.arch, len(S2_MODEL_BANDS))),
        "training": {
            "dataset": "OSCD (Daudt et al. 2018), HF mirror blanchon/OSCD_MSI",
            "processing_level": "L1C",
            "train_cities": tr_cities,
            "extra_training_pairs": [
                {"name": p.name, "shape": list(p.mask.shape), "change_fraction": float(p.mask.mean())} for p in extra
            ],
            "extra_share": a.extra_share
            if a.extra_share is not None
            else (round(sum(p.mask.size for p in extra) / sum(p.mask.size for p in tr), 4) if extra else None),
            "device": a.device,
            "mixed_precision": amp,
            "val_cities": [p.name for p in va],
            "excluded_cities": a.exclude_cities,
            "early_stopping": bool(va),
            "test_cities": "OSCD official test split (10 cities), untouched during training",
            "iters": a.iters,
            "batch": a.batch,
            "patch": a.patch,
            "lr": a.lr,
            "optimizer": "AdamW+OneCycle",
            "loss": "BCE + 0.5*Dice",
            "augmentation": "rot90, flip, date swap, 50% change-centred crops",
            "normalisation": "joint per-pair per-band median/IQR (terramind.ai.data.normalise_pair)",
            "pretrained_encoder": None
            if not a.pretrained
            else {
                "weights": f"{PRETRAINED_SOURCES[a.arch][0]}, Sentinel-2 L1C 13 bands (Wang et al. 2022), via torchgeo",
                "source": PRETRAINED_SOURCES[a.arch][1],
                "licence": "CC-BY-4.0",
                "sha256": sha256_file(pathlib.Path(a.pretrained)),
                "bands_kept": S2_MODEL_BANDS,
                "encoder_lr_factor": a.encoder_lr,
            },
            "members": stats,
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "calibration": {
            "method": "Platt (T, b) on ensemble mean, validation cities"
            if va
            else "none here (T=1, b=0); set from out-of-fold predictions by run_benchmarks.py --cv-dir",
            "val_nll_before": nll0,
            "val_nll_after": nll1,
        },
        "limitations": [
            "Trained on 11 OSCD cities of urban change"
            + (f" plus {len(extra)} extra pairs" if extra else "")
            + "; not validated for floods, fires or crops.",
            "Trained on L1C top-of-atmosphere reflectance; L2A input is a domain shift.",
            "10 m resolution: changes narrower than ~20 m are often undetectable.",
            "OSCD licence restricts use to research; commercial use requires separate training data.",
        ],
    }
    (out / "card.json").write_text(json.dumps(card, indent=2))
    log("done")


if __name__ == "__main__":
    main()
