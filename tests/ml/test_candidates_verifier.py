"""Candidate pool (model + classical CVA) and the sign-constrained object verifier (DECISIONS.md D16)."""

import numpy as np
import torch

from terramind.ai.change import candidate_objects
from terramind.ai.models import build_model
from terramind.ai.verifier import VERIFIER_FEATURES, ObjectVerifier


def _pair():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.1, (4, 64, 64)).astype(np.float32)
    b = a.copy()
    b[:, 5:15, 5:15] += 3.0  # change the model sees
    b[:, 40:50, 40:50] += 3.0  # change the model misses
    prob = np.zeros((64, 64), np.float32)
    prob[5:15, 5:15] = 0.9
    return a, b, prob, np.ones((64, 64), bool)


def test_model_pool_has_only_model_objects():
    a, b, prob, valid = _pair()
    lab, n, cva_only, cva_rel = candidate_objects(prob, 0.5, a, b, valid, 6, use_cva=False)
    assert n == 1 and not cva_only.any() and cva_rel.shape == (64, 64)


def test_cva_adds_missed_change_flagged_and_without_duplicates():
    a, b, prob, valid = _pair()
    lab, n, cva_only, _ = candidate_objects(prob, 0.5, a, b, valid, 6, use_cva=True)
    assert n == 2 and cva_only.tolist() == [False, True]
    assert lab[45, 45] == 2 and lab[10, 10] == 1  # the CVA copy of the model object was not added again


def _feats(n, rng):
    return [
        {
            "p_mean": rng.uniform(),
            "log_area": rng.uniform(2, 6),
            "cloud_frac": rng.uniform(),
            "p_mean_x_cloud": 0.0,
        }
        for _ in range(n)
    ]


def test_verifier_respects_sign_constraints_even_against_the_data():
    rng = np.random.default_rng(1)
    f = _feats(400, rng)
    for x in f:
        x["p_mean_x_cloud"] = x["p_mean"] * x["cloud_frac"]
    # adversarial labels: high confidence -> false, cloudy -> true
    y = np.array([x["p_mean"] < 0.5 and x["cloud_frac"] > 0.5 for x in f])
    v = ObjectVerifier.fit(f, y)
    c = dict(zip(v.features, v.coef))
    assert v.features == VERIFIER_FEATURES
    assert c["p_mean"] >= 0 and c["cloud_frac"] <= 0 and c["p_mean_x_cloud"] <= 0


def test_verifier_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    f = _feats(200, rng)
    y = np.array([x["p_mean"] > 0.5 for x in f])
    v = ObjectVerifier.fit(f, y, sample_weight=np.ones(200))
    v.save(tmp_path / "v.json")
    w = ObjectVerifier.load(tmp_path / "v.json")
    assert np.allclose(v.predict_proba(f), w.predict_proba(f))
    assert v.predict_proba([{**f[0], "p_mean": 0.9}])[0] > v.predict_proba([{**f[0], "p_mean": 0.1}])[0]


def test_siam_resnet18_shapes_any_size():
    m = build_model("siam_resnet18", 10).eval()
    for s in (32, 77):
        x = torch.zeros(1, 10, s, s)
        assert m(x, x).shape == (1, 1, s, s)


def test_siam_resnet50_shapes_and_resnet18_keys_unchanged():
    m = build_model("siam_resnet50", 10).eval()
    x = torch.zeros(1, 10, 45, 45)
    assert m(x, x).shape == (1, 1, 45, 45)
    # The ResNet-18 variant must keep the state-dict keys of the committed checkpoints.
    keys = set(build_model("siam_resnet18", 10).state_dict())
    assert not any(k.startswith("reduce.") for k in keys) and "dec.0.up.weight" in keys


def test_extra_training_data_is_validated(tmp_path):
    import importlib.util
    import pathlib

    import pytest

    path = pathlib.Path(__file__).resolve().parents[2] / "research/experiments/train_change_models.py"
    spec = importlib.util.spec_from_file_location("train_change_models", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ok, bad = tmp_path / "ok", tmp_path / "bad"
    ok.mkdir()
    bad.mkdir()
    img = np.ones((13, 40, 40), np.uint16)
    mask = np.zeros((40, 40), np.uint8)
    np.savez(ok / "p.npz", image1=img, image2=img, mask=mask)
    pairs = mod.load_extra([str(ok)])
    assert len(pairs) == 1 and pairs[0].image1.shape == (10, 40, 40)
    np.savez(bad / "p.npz", image1=img[:10], image2=img[:10], mask=mask)
    with pytest.raises(SystemExit):
        mod.load_extra([str(bad)])
    np.savez(bad / "p.npz", image1=img, image2=img, mask=mask + 2)
    with pytest.raises(SystemExit):
        mod.load_extra([str(bad)])
