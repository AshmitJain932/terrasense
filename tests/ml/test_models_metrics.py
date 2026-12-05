import json

import numpy as np
import pytest
import torch

from terramind.ai.data import normalise_pair
from terramind.ai.inference import load_ensemble, sliding_logits
from terramind.ai.metrics import brier, ece, object_metrics, otsu_threshold, prf, risk_coverage
from terramind.ai.models import ARCHITECTURES, build_model


@pytest.mark.parametrize("arch", sorted(ARCHITECTURES))
@pytest.mark.parametrize("hw", [(64, 64), (37, 53)])
def test_model_shapes(arch, hw):
    m = build_model(arch, 10).eval()
    a = torch.randn(2, 10, *hw)
    b = torch.randn(2, 10, *hw)
    with torch.no_grad():
        out = m(a, b)
    assert out.shape == (2, 1, *hw)
    assert torch.isfinite(out).all()


def test_siamese_is_symmetric_for_identical_inputs():
    m = build_model("fc_siam_diff", 10).eval()
    a = torch.randn(1, 10, 32, 32)
    with torch.no_grad():
        o1 = m(a, a)
        o2 = m(a, a.clone())
    assert torch.allclose(o1, o2)


def test_sliding_window_matches_full_image_shape():
    m = build_model("fc_siam_diff", 10).eval()
    a = np.random.randn(10, 300, 270).astype(np.float32)
    lg = sliding_logits(m, a, a.copy(), tile=128, overlap=16)
    assert lg.shape == (300, 270) and np.isfinite(lg).all()


def test_normalise_pair_preserves_difference_sign():
    a = np.full((2, 10, 10), 100.0)
    b = np.full((2, 10, 10), 100.0)
    b[:, :5] = 300
    an, bn = normalise_pair(a, b)
    assert (bn[:, :5] > an[:, :5]).all() and np.allclose(an[:, 5:], bn[:, 5:])


def test_normalise_pair_stats_mask_does_not_erase_pixels():
    """Regression: pixels excluded from the statistics (e.g. flagged cloud) must keep their values."""
    rng = np.random.default_rng(0)
    a = rng.normal(100, 10, (2, 20, 20))
    b = a.copy()
    b[:, :4, :4] += 200
    valid = np.ones((20, 20), bool)
    valid[-1] = False
    stats = valid.copy()
    stats[:4, :4] = False
    an, bn = normalise_pair(a, b, valid, stats_mask=stats)
    assert (bn[:, :4, :4] - an[:, :4, :4] > 5).all()
    assert (an[:, -1] == 0).all() and (bn[:, -1] == 0).all()


def test_ensemble_hash_check(tmp_path):
    m = build_model("fc_siam_diff", 10)
    torch.save(m.state_dict(), tmp_path / "member_0.pt")
    card = {
        "name": "t",
        "arch": "fc_siam_diff",
        "bands": list("abcdefghij"),
        "members": ["member_0.pt"],
        "member_sha256": ["0" * 64],
    }
    (tmp_path / "card.json").write_text(json.dumps(card))
    with pytest.raises(RuntimeError, match="do not match"):
        load_ensemble(tmp_path)
    card.pop("member_sha256")
    (tmp_path / "card.json").write_text(json.dumps(card))
    ens = load_ensemble(tmp_path)
    out = ens.predict(np.zeros((10, 40, 40), np.float32), np.zeros((10, 40, 40), np.float32))
    assert set(out) == {"prob", "member_std", "mutual_info", "entropy"}
    assert (out["mutual_info"] >= 0).all()


def test_calibration_metrics():
    rng = np.random.default_rng(0)
    p = rng.random(200_000)
    y = rng.random(200_000) < p  # perfectly calibrated by construction
    assert ece(p, y) < 0.01
    assert ece(np.clip(p * 0.5, 0, 1), y) > 0.2
    assert brier(y.astype(float), y) == 0


def test_prf_and_risk_coverage():
    assert prf({"tp": 5, "fp": 5, "fn": 0, "tn": 0})["precision"] == 0.5
    correct = np.array([1, 1, 1, 0, 0])
    conf = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    cov, risk, aurc = risk_coverage(correct, conf)
    assert risk[2] == 0 and risk[-1] == pytest.approx(0.4) and aurc < 0.2


def test_object_metrics():
    gt = np.zeros((100, 100), bool)
    gt[10:20, 10:20] = True
    pred = gt.copy()
    pred[50:55, 50:55] = True
    m = object_metrics(pred, gt)
    assert m["tp_objects"] == 1 and m["fp_objects"] == 1 and m["object_recall"] == 1.0
    assert m["fp_per_km2"] == pytest.approx(1 / 1.0)


def test_otsu_bimodal():
    x = np.concatenate([np.random.default_rng(0).normal(0, 1, 5000), np.random.default_rng(1).normal(10, 1, 5000)])
    assert 3 < otsu_threshold(x) < 7
