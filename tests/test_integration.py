import sys
import os
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sae import (
    BatchAbsoluteKSAE,
    BatchTopKSAE,
    GatedSAE,
    JumpReLUSAE,
    ReLUSAE,
    BaseAutoencoder,
)
from steering import compute_dim, activation_addition, directional_ablation, latent_clamping
from metrics import compute_mse, compute_nmse, compute_loss_recovered_score
from feature_analysis import (
    top_activating_examples,
    detect_bidirectional_feature,
    compute_feature_statistics,
)


EXPECTED_KEYS = {
    "sae_out", "feature_acts", "num_dead_features", "loss",
    "l1_loss", "l2_loss", "l0_norm", "l1_norm", "aux_loss",
    "positive_features", "negative_features",
}


def _make_cfg(act_size=16, dict_size=64, k=4, device="cpu", **overrides):
    cfg = {
        "act_size": act_size,
        "dict_size": dict_size,
        "k": k,
        "seed": 42,
        "device": device,
        "dtype": torch.float32,
        "l1_coeff": 0.004,
        "aux_penalty": 1 / 32,
        "n_batches_to_dead": 5,
        "top_k_aux": 16,
        "input_unit_norm": False,
        "bandwidth": 0.001,
    }
    cfg.update(overrides)
    return cfg


class TestSAEVariantConsistency:
    def test_all_variants_same_interface(self):
        cfg = _make_cfg()
        x = torch.randn(4, cfg["act_size"])
        core_keys = {
            "sae_out", "feature_acts", "num_dead_features", "loss",
            "l1_loss", "l2_loss", "l0_norm", "l1_norm",
            "positive_features", "negative_features",
        }
        for SAEClass in [BatchAbsoluteKSAE, BatchTopKSAE, GatedSAE, ReLUSAE, JumpReLUSAE]:
            sae = SAEClass(cfg)
            out = sae(x)
            assert core_keys.issubset(set(out.keys())), (
                f"{SAEClass.__name__} missing keys: {core_keys - set(out.keys())}"
            )
            assert out["sae_out"].shape == x.shape
            assert out["feature_acts"].shape == (4, cfg["dict_size"])

    def test_all_variants_compatible_with_same_cfg(self):
        cfg = _make_cfg()
        x = torch.randn(8, cfg["act_size"])
        for SAEClass in [BatchAbsoluteKSAE, BatchTopKSAE, GatedSAE, ReLUSAE, JumpReLUSAE]:
            sae = SAEClass(cfg)
            out = sae(x)
            assert out["loss"].dim() == 0
            assert out["l2_loss"].dim() == 0
            assert not torch.isnan(out["loss"])


class TestSteeringWithSAE:
    def test_clamping_with_abstopk(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(4, cfg["act_size"])
        clamped = latent_clamping(sae, x, feature_idx=0, clamp_value=5.0)
        assert clamped.shape == x.shape
        assert not torch.isnan(clamped).any()

    def test_clamping_with_topk(self):
        cfg = _make_cfg()
        sae = BatchTopKSAE(cfg)
        x = torch.randn(4, cfg["act_size"])
        clamped = latent_clamping(sae, x, feature_idx=0, clamp_value=5.0)
        assert clamped.shape == x.shape

    def test_dim_with_random_activations(self):
        pos = torch.randn(32, 64) + 2.0
        neg = torch.randn(32, 64) - 2.0
        d = compute_dim(pos, neg, normalize=True)
        x = torch.randn(4, 64)
        steered = activation_addition(x, d, alpha=5.0)
        assert steered.shape == x.shape
        assert not torch.isnan(steered).any()

    def test_ablation_with_dim_direction(self):
        pos = torch.randn(32, 64) + 2.0
        neg = torch.randn(32, 64) - 2.0
        d = compute_dim(pos, neg)
        x = torch.randn(4, 64)
        ablated = directional_ablation(x, d)
        assert ablated.shape == x.shape


class TestMetricsWithSAE:
    def test_mse_from_sae_output(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        mse = compute_mse(x, out["sae_out"])
        assert isinstance(mse, float)
        assert mse >= 0

    def test_nmse_from_sae_output(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        nmse = compute_nmse(x, out["sae_out"])
        assert isinstance(nmse, float)
        assert nmse >= 0

    def test_loss_recovered_formula(self):
        score = compute_loss_recovered_score(h_orig=3.0, h_star=4.0, h_zero=10.0)
        assert score == pytest.approx(0.857, abs=0.01)


class TestFeatureAnalysisWithSAE:
    def test_bidirectional_detection_with_abstopk(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(32, cfg["act_size"])
        out = sae(x)
        acts = out["feature_acts"]
        bidirectional_count = sum(
            detect_bidirectional_feature(acts, i)
            for i in range(cfg["dict_size"])
        )
        assert bidirectional_count > 0

    def test_top_activating_with_sae(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(16, cfg["act_size"])
        out = sae(x)
        indices, values = top_activating_examples(out["feature_acts"], feature_idx=0, k=3)
        assert len(indices) == 3
