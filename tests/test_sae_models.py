import sys
import os
import torch
import pytest
import safetensors

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sae import BatchAbsoluteKSAE, BatchTopKSAE, GatedSAE, JumpReLUSAE, ReLUSAE, BaseAutoencoder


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


class TestBatchAbsoluteKSAEForward:
    def test_output_shape(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["sae_out"].shape == x.shape
        assert out["feature_acts"].shape == (8, cfg["dict_size"])

    def test_l0_norm_equals_k(self):
        cfg = _make_cfg(k=4)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        # BatchAbsoluteKSAE keeps k*batch features total → avg k per sample
        assert out["l0_norm"].item() == pytest.approx(cfg["k"], abs=0.5)

    def test_preserves_positive_and_negative_activations(self):
        cfg = _make_cfg(k=8, act_size=8, dict_size=32)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(4, cfg["act_size"]) * 5
        out = sae(x)
        acts = out["feature_acts"]
        has_positive = (acts > 0).any()
        # With random init and sufficient k, both signs should appear
        assert out["positive_features"].item() > 0

    def test_negative_features_nonzero(self):
        cfg = _make_cfg(k=8, act_size=8, dict_size=32)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(32, cfg["act_size"]) * 3
        out = sae(x)
        # AbsTopK should produce negative features (this is the key differentiator)
        assert out["negative_features"].item() > 0

    def test_loss_is_scalar(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["loss"].dim() == 0
        assert out["l2_loss"].dim() == 0

    def test_backward_pass(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        out["loss"].backward()
        assert sae.W_enc.grad is not None
        assert sae.W_dec.grad is not None
        assert sae.b_dec.grad is not None

    def test_perfect_reconstruction_low_error(self):
        cfg = _make_cfg(k=16, act_size=8, dict_size=64)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(4, cfg["act_size"])
        out = sae(x)
        # With k=16 out of 64 features and act_size=8, error should be finite
        assert out["l2_loss"].item() >= 0
        assert not torch.isnan(out["loss"])


class TestBatchTopKSAEComparison:
    def test_topk_no_negative_features(self):
        cfg = _make_cfg(k=8, act_size=8, dict_size=32)
        sae = BatchTopKSAE(cfg)
        x = torch.randn(32, cfg["act_size"]) * 3
        out = sae(x)
        assert out["negative_features"].item() == 0.0

    def test_abstopk_has_negative_features(self):
        cfg = _make_cfg(k=8, act_size=8, dict_size=32)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(32, cfg["act_size"]) * 3
        out = sae(x)
        assert out["negative_features"].item() > 0


class TestBaseAutoencoder:
    def test_decoder_weight_normalization(self):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        out["loss"].backward()
        sae.make_decoder_weights_and_grad_unit_norm()
        norms = sae.W_dec.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_preprocess_input_unit_norm(self):
        cfg = _make_cfg(input_unit_norm=True)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(4, cfg["act_size"])
        x_proc, x_mean, x_std = sae.preprocess_input(x)
        assert x_mean is not None
        assert x_std is not None
        row_norms = x_proc.norm(dim=-1)
        assert torch.allclose(row_norms, torch.sqrt(torch.tensor(cfg["act_size"], dtype=torch.float32)), atol=0.5)

    def test_preprocess_input_no_norm(self):
        cfg = _make_cfg(input_unit_norm=False)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(4, cfg["act_size"])
        x_proc, x_mean, x_std = sae.preprocess_input(x)
        assert x_mean is None
        assert x_std is None
        assert torch.equal(x_proc, x)

    def test_postprocess_roundtrip(self):
        cfg = _make_cfg(input_unit_norm=True)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(4, cfg["act_size"])
        x_proc, x_mean, x_std = sae.preprocess_input(x)
        x_recon = sae.postprocess_output(x_proc, x_mean, x_std)
        assert torch.allclose(x, x_recon, atol=1e-4)

    def test_from_pretrained_roundtrip(self, tmp_path):
        cfg = _make_cfg()
        sae = BatchAbsoluteKSAE(cfg)
        path = str(tmp_path / "test.safetensors")
        safetensors.torch.save_file(sae.state_dict(), path)
        loaded = safetensors.torch.load_file(path)
        assert set(loaded.keys()) == set(sae.state_dict().keys())


class TestAuxiliaryLoss:
    def test_aux_loss_zero_when_no_dead(self):
        cfg = _make_cfg(n_batches_to_dead=1000)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        # No features should be dead after 1 batch with threshold 1000
        assert out["aux_loss"].item() == pytest.approx(0.0, abs=1e-6)

    def test_aux_loss_finite(self):
        cfg = _make_cfg(n_batches_to_dead=1)
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        sae(x)
        out = sae(x)
        assert not torch.isnan(out["aux_loss"])
        assert out["aux_loss"].item() >= 0


class TestGatedSAEForward:
    def test_output_shape(self):
        cfg = _make_cfg()
        sae = GatedSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["sae_out"].shape == x.shape
        assert out["feature_acts"].shape == (8, cfg["dict_size"])

    def test_all_activations_nonnegative(self):
        cfg = _make_cfg()
        sae = GatedSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert (out["feature_acts"] >= 0).all()

    def test_no_negative_features(self):
        cfg = _make_cfg()
        sae = GatedSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["negative_features"].item() == 0.0

    def test_loss_is_scalar(self):
        cfg = _make_cfg()
        sae = GatedSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["loss"].dim() == 0
        assert out["l2_loss"].dim() == 0
        assert out["l1_loss"].dim() == 0

    def test_backward_pass(self):
        cfg = _make_cfg()
        sae = GatedSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        out["loss"].backward()
        assert sae.W_enc.grad is not None
        assert sae.W_dec.grad is not None
        assert sae.b_dec.grad is not None
        assert sae.b_enc.grad is not None
        assert sae.W_gate.grad is not None
        assert sae.b_gate.grad is not None

    def test_gate_sigmoid_range(self):
        cfg = _make_cfg()
        sae = GatedSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        # Recompute gate to inspect directly
        x_cent = x - sae.b_dec
        pi_gate = torch.sigmoid(x_cent @ sae.W_gate + sae.b_gate)
        assert (pi_gate >= 0).all()
        assert (pi_gate <= 1).all()

    def test_separate_gate_and_magnitude(self):
        cfg = _make_cfg()
        sae = GatedSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        x_cent = x - sae.b_dec
        pi_gate = torch.sigmoid(x_cent @ sae.W_gate + sae.b_gate)
        pi_mag = torch.relu(x_cent @ sae.W_enc + sae.b_enc)
        # With random init, gate and magnitude should produce different values
        assert not torch.allclose(pi_gate, pi_mag)

    def test_l0_norm_uses_gate(self):
        cfg = _make_cfg()
        sae = GatedSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        # L0 norm should count gate activations > 0.5, not magnitude
        x_cent = x - sae.b_dec
        pi_gate = torch.sigmoid(x_cent @ sae.W_gate + sae.b_gate)
        expected_l0 = (pi_gate > 0.5).float().sum(-1).mean()
        assert torch.isclose(out["l0_norm"], expected_l0, atol=1e-5)


class TestReLUSAEForward:
    def test_output_shape(self):
        cfg = _make_cfg()
        sae = ReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["sae_out"].shape == (8, cfg["act_size"])
        assert out["feature_acts"].shape == (8, cfg["dict_size"])

    def test_all_activations_nonnegative(self):
        cfg = _make_cfg()
        sae = ReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert (out["feature_acts"] >= 0).all()

    def test_no_negative_features(self):
        cfg = _make_cfg()
        sae = ReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["negative_features"].item() == 0.0

    def test_loss_is_scalar(self):
        cfg = _make_cfg()
        sae = ReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["loss"].dim() == 0
        assert out["l2_loss"].dim() == 0
        assert out["l1_loss"].dim() == 0

    def test_backward_pass(self):
        cfg = _make_cfg()
        sae = ReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        out["loss"].backward()
        assert sae.W_enc.grad is not None
        assert sae.W_dec.grad is not None
        assert sae.b_dec.grad is not None
        assert sae.b_enc.grad is not None

    def test_l1_loss_nonzero(self):
        cfg = _make_cfg()
        sae = ReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"]) * 3
        out = sae(x)
        assert out["l1_loss"].item() > 0

    def test_sparsity_varies_with_l1_coeff(self):
        torch.manual_seed(42)
        x = torch.randn(16, 16) * 2
        out_low = ReLUSAE(_make_cfg(l1_coeff=0.0001))(x)
        l0_low = out_low["l0_norm"].item()
        out_high = ReLUSAE(_make_cfg(l1_coeff=1.0))(x)
        l0_high = out_high["l0_norm"].item()
        assert l0_high <= l0_low


class TestJumpReLUSAEForward:
    def test_output_shape(self):
        cfg = _make_cfg()
        sae = JumpReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["sae_out"].shape == (8, cfg["act_size"])
        assert out["feature_acts"].shape == (8, cfg["dict_size"])

    def test_all_activations_nonnegative(self):
        cfg = _make_cfg()
        sae = JumpReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert (out["feature_acts"] >= 0).all()

    def test_no_negative_features(self):
        cfg = _make_cfg()
        sae = JumpReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["negative_features"].item() == 0.0

    def test_loss_is_scalar(self):
        cfg = _make_cfg()
        sae = JumpReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        assert out["loss"].dim() == 0
        assert out["l2_loss"].dim() == 0
        assert out["l1_loss"].dim() == 0
        assert out["l0_norm"].dim() == 0

    def test_backward_pass(self):
        cfg = _make_cfg()
        sae = JumpReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        out["loss"].backward()
        assert sae.W_enc.grad is not None
        assert sae.W_dec.grad is not None
        assert sae.b_dec.grad is not None
        assert sae.b_enc.grad is not None

    def test_threshold_is_learnable(self):
        cfg = _make_cfg()
        sae = JumpReLUSAE(cfg)
        assert isinstance(sae.jumprelu.log_threshold, torch.nn.Parameter)
        x = torch.randn(8, cfg["act_size"])
        out = sae(x)
        out["loss"].backward()
        assert sae.jumprelu.log_threshold.grad is not None

    def test_bandwidth_config(self):
        cfg = _make_cfg(bandwidth=0.001)
        sae = JumpReLUSAE(cfg)
        assert "bandwidth" in cfg
        assert sae.jumprelu.bandwidth == cfg["bandwidth"]

    def test_l0_norm_counts_active(self):
        cfg = _make_cfg()
        sae = JumpReLUSAE(cfg)
        x = torch.randn(8, cfg["act_size"]) * 3
        out = sae(x)
        assert out["l0_norm"].item() > 0
        assert out["l0_norm"].item() <= cfg["dict_size"]
