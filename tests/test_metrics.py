import sys
import os
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metrics import compute_mse, compute_nmse, compute_loss_recovered_score, compute_scr_score, compute_tpp_score


class TestComputeMSE:
    def test_zero_error(self):
        x = torch.randn(32, 128)
        assert compute_mse(x, x) == pytest.approx(0.0, abs=1e-8)

    def test_known_value(self):
        x = torch.ones(2, 4)
        x_hat = torch.zeros(2, 4)
        # MSE = mean((1-0)^2) = 1.0
        assert compute_mse(x, x_hat) == pytest.approx(1.0, abs=1e-6)

    def test_per_sample_averaging(self):
        x = torch.tensor([[2.0, 0.0], [0.0, 0.0]])
        x_hat = torch.zeros(2, 2)
        # (4+0)/4 + (0+0)/4 = 1.0
        assert compute_mse(x, x_hat) == pytest.approx(1.0, abs=1e-6)

    def test_returns_float(self):
        x = torch.randn(4, 8)
        assert isinstance(compute_mse(x, x), float)


class TestComputeNMSE:
    def test_zero_error(self):
        x = torch.randn(32, 128)
        assert compute_nmse(x, x) == pytest.approx(0.0, abs=1e-8)

    def test_known_error(self):
        x = torch.ones(1, 4)
        x_hat = torch.zeros(1, 4)
        # ||x-x_hat||^2 = 4, ||x||^2 = 4, nMSE = 1.0
        assert compute_nmse(x, x_hat) == pytest.approx(1.0, abs=1e-6)

    def test_per_sample_averaging(self):
        x = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        x_hat = torch.tensor([[0.5, 0.0], [0.0, 0.0]])
        # sample 0: 0.25/1.0=0.25, sample 1: 1.0/1.0=1.0, avg=0.625
        assert compute_nmse(x, x_hat) == pytest.approx(0.625, abs=1e-5)

    def test_returns_float(self):
        x = torch.randn(4, 8)
        assert isinstance(compute_nmse(x, x), float)


class TestComputeLossRecoveredScore:
    def test_perfect_reconstruction(self):
        # h_star == h_orig -> score should be close to 1.0
        score = compute_loss_recovered_score(h_orig=3.0, h_star=3.0, h_zero=10.0)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_zero_ablation(self):
        # h_star == h_zero -> score should be 0.0
        score = compute_loss_recovered_score(h_orig=3.0, h_star=10.0, h_zero=10.0)
        assert score == pytest.approx(0.0, abs=1e-6)

    def test_formula(self):
        # (h_star - h_zero) / (h_orig - h_zero)
        score = compute_loss_recovered_score(h_orig=3.0, h_star=5.0, h_zero=11.0)
        expected = (5.0 - 11.0) / (3.0 - 11.0)
        assert score == pytest.approx(expected, abs=1e-6)


class TestComputeSCRScore:
    def test_perfect_removal(self):
        # A_abl == A_oracle -> score = 1.0
        score = compute_scr_score(a_abl=0.9, a_base=0.3, a_oracle=0.9)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_no_improvement(self):
        # A_abl == A_base -> score = 0.0
        score = compute_scr_score(a_abl=0.3, a_base=0.3, a_oracle=0.9)
        assert score == pytest.approx(0.0, abs=1e-6)

    def test_half_improvement(self):
        score = compute_scr_score(a_abl=0.6, a_base=0.3, a_oracle=0.9)
        expected = (0.6 - 0.3) / (0.9 - 0.3)
        assert score == pytest.approx(expected, abs=1e-6)

    def test_returns_float(self):
        score = compute_scr_score(a_abl=0.5, a_base=0.2, a_oracle=0.8)
        assert isinstance(score, float)


class TestComputeTPPScore:
    def test_perfect_disentanglement(self):
        same_class_deltas = [0.5, 0.6, 0.4]
        diff_class_deltas = [0.0, 0.01, -0.01]
        score = compute_tpp_score(same_class_deltas, diff_class_deltas)
        expected = (0.5 + 0.6 + 0.4) / 3 - (0.0 + 0.01 + (-0.01)) / 3
        assert score == pytest.approx(expected, abs=1e-6)

    def test_no_disentanglement(self):
        deltas = [0.3, 0.3, 0.3]
        score = compute_tpp_score(deltas, deltas)
        assert score == pytest.approx(0.0, abs=1e-6)

    def test_returns_float(self):
        score = compute_tpp_score([0.1, 0.2], [0.0, 0.0])
        assert isinstance(score, float)
