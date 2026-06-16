import sys
import os
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from steering import compute_dim, activation_addition, directional_ablation, latent_clamping


class TestComputeDim:
    def test_dim_vector_shape(self):
        pos = torch.randn(32, 128)
        neg = torch.randn(32, 128)
        dim = compute_dim(pos, neg)
        assert dim.shape == (128,)

    def test_identical_distributions(self):
        data = torch.randn(64, 64)
        dim = compute_dim(data[:32], data[32:])
        assert dim.norm().item() < 5.0  # Should be close to 0

    def test_known_offset(self):
        offset = torch.ones(64) * 3.0
        neg = torch.randn(32, 64)
        pos = neg + offset.unsqueeze(0)
        dim = compute_dim(pos, neg)
        assert torch.allclose(dim, offset, atol=0.5)

    def test_batched_computation(self):
        pos = torch.randn(100, 256)
        neg = torch.randn(100, 256)
        dim = compute_dim(pos, neg)
        assert dim.shape == (256,)
        assert not torch.isnan(dim).any()

    def test_normalized_dim(self):
        pos = torch.randn(32, 64) + 2.0
        neg = torch.randn(32, 64) - 2.0
        dim = compute_dim(pos, neg, normalize=True)
        assert dim.norm().item() == pytest.approx(1.0, abs=1e-5)

    def test_single_sample(self):
        pos = torch.tensor([[1.0, 2.0, 3.0]])
        neg = torch.tensor([[0.0, 0.0, 0.0]])
        dim = compute_dim(pos, neg)
        assert torch.allclose(dim, torch.tensor([1.0, 2.0, 3.0]))


class TestActivationAddition:
    def test_addition_increases_activation(self):
        x = torch.tensor([[1.0, 2.0]])
        d = torch.tensor([0.5, 0.5])
        result = activation_addition(x, d, alpha=2.0)
        expected = torch.tensor([[2.0, 3.0]])
        assert torch.allclose(result, expected)

    def test_zero_alpha_identity(self):
        x = torch.randn(4, 8)
        d = torch.randn(8)
        result = activation_addition(x, d, alpha=0.0)
        assert torch.allclose(result, x)

    def test_known_direction(self):
        d = torch.tensor([1.0, 0.0])
        x = torch.tensor([[0.0, 0.0]])
        result = activation_addition(x, d, alpha=2.0)
        assert torch.allclose(result, torch.tensor([[2.0, 0.0]]))

    def test_shape_preserved(self):
        x = torch.randn(8, 64)
        d = torch.randn(64)
        result = activation_addition(x, d, alpha=1.5)
        assert result.shape == x.shape


class TestDirectionalAblation:
    def test_ablation_removes_component(self):
        d = torch.tensor([1.0, 0.0, 0.0])
        x = torch.tensor([[3.0, 4.0, 5.0]])
        result = directional_ablation(x, d, alpha=1.0)
        # x component along d should be zeroed
        assert result[0, 0].item() == pytest.approx(0.0, abs=1e-5)
        # y and z components preserved
        assert result[0, 1].item() == pytest.approx(4.0, abs=1e-5)
        assert result[0, 2].item() == pytest.approx(5.0, abs=1e-5)

    def test_zero_alpha_identity(self):
        x = torch.randn(4, 8)
        d = torch.randn(8)
        result = directional_ablation(x, d, alpha=0.0)
        assert torch.allclose(result, x)

    def test_orthogonal_unchanged(self):
        d = torch.tensor([1.0, 0.0, 0.0])
        x = torch.tensor([[0.0, 3.0, 4.0]])  # orthogonal to d
        result = directional_ablation(x, d, alpha=1.0)
        assert torch.allclose(result, x, atol=1e-5)

    def test_parallel_removed(self):
        d = torch.tensor([1.0, 0.0, 0.0])
        x = torch.tensor([[5.0, 0.0, 0.0]])  # parallel to d
        result = directional_ablation(x, d, alpha=1.0)
        assert result.norm().item() < 1e-5

    def test_shape_preserved(self):
        x = torch.randn(8, 64)
        d = torch.randn(64)
        result = directional_ablation(x, d, alpha=0.5)
        assert result.shape == x.shape

    def test_unnormalized_direction(self):
        d = torch.tensor([3.0, 0.0, 0.0])  # not unit norm
        x = torch.tensor([[6.0, 4.0, 0.0]])
        result = directional_ablation(x, d, alpha=1.0)
        # Should still remove projection onto d direction
        assert result[0, 0].item() == pytest.approx(0.0, abs=1e-4)
        assert result[0, 1].item() == pytest.approx(4.0, abs=1e-4)


class TestLatentClamping:
    def test_clamp_sets_feature(self):
        from sae import BatchAbsoluteKSAE

        cfg = {
            "act_size": 8, "dict_size": 32, "k": 4, "seed": 42,
            "device": "cpu", "dtype": torch.float32, "l1_coeff": 0.004,
            "aux_penalty": 1/32, "n_batches_to_dead": 5, "top_k_aux": 16,
            "input_unit_norm": False,
        }
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(2, 8)
        clamped = latent_clamping(sae, x, feature_idx=0, clamp_value=5.0)
        assert clamped.shape == x.shape

    def test_clamp_value_applied(self):
        from sae import BatchAbsoluteKSAE

        cfg = {
            "act_size": 8, "dict_size": 32, "k": 4, "seed": 42,
            "device": "cpu", "dtype": torch.float32, "l1_coeff": 0.004,
            "aux_penalty": 1/32, "n_batches_to_dead": 5, "top_k_aux": 16,
            "input_unit_norm": False,
        }
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(2, 8)
        # Run forward to get activations, clamp feature 0, reconstruct
        output = sae(x)
        acts = output["feature_acts"].clone()
        acts[:, 0] = 10.0
        expected = acts @ sae.W_dec + sae.b_dec
        result = latent_clamping(sae, x, feature_idx=0, clamp_value=10.0)
        assert torch.allclose(result, expected, atol=1e-4)

    def test_multiple_features_clamp(self):
        from sae import BatchAbsoluteKSAE

        cfg = {
            "act_size": 8, "dict_size": 32, "k": 4, "seed": 42,
            "device": "cpu", "dtype": torch.float32, "l1_coeff": 0.004,
            "aux_penalty": 1/32, "n_batches_to_dead": 5, "top_k_aux": 16,
            "input_unit_norm": False,
        }
        sae = BatchAbsoluteKSAE(cfg)
        x = torch.randn(2, 8)
        clamped = latent_clamping(sae, x, feature_idx=[0, 1], clamp_value=5.0)
        assert clamped.shape == x.shape
