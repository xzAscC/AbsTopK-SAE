import sys
import os
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from feature_analysis import (
    top_activating_examples,
    top_negative_activating_examples,
    detect_bidirectional_feature,
    compute_feature_statistics,
)


class TestTopActivatingExamples:
    def test_returns_correct_indices(self):
        acts = torch.tensor([[1.0, -2.0, 5.0, 0.5, -1.0],
                              [3.0, -1.0, 2.0, 4.0, 0.0]])
        indices, values = top_activating_examples(acts, feature_idx=3, k=1)
        assert indices[0].item() == 1  # row 1 has highest activation for feature 3

    def test_returns_correct_values(self):
        acts = torch.tensor([[1.0, -2.0, 5.0, 0.5, -1.0],
                              [3.0, -1.0, 2.0, 4.0, 0.0]])
        indices, values = top_activating_examples(acts, feature_idx=3, k=1)
        assert values[0].item() == pytest.approx(4.0)

    def test_shape(self):
        acts = torch.randn(32, 64)
        indices, values = top_activating_examples(acts, feature_idx=0, k=5)
        assert indices.shape == (5,)
        assert values.shape == (5,)

    def test_multiple_features(self):
        acts = torch.randn(32, 64)
        for feat_idx in [0, 10, 30, 63]:
            indices, values = top_activating_examples(acts, feature_idx=feat_idx, k=3)
            assert len(indices) == 3


class TestTopNegativeActivatingExamples:
    def test_returns_most_negative(self):
        acts = torch.tensor([[1.0, -2.0, 5.0, -0.5, -3.0],
                              [3.0, -1.0, 2.0, -4.0, 0.0]])
        indices, values = top_negative_activating_examples(acts, feature_idx=3, k=1)
        assert indices[0].item() == 1
        assert values[0].item() == pytest.approx(-4.0)

    def test_shape(self):
        acts = torch.randn(32, 64)
        indices, values = top_negative_activating_examples(acts, feature_idx=0, k=5)
        assert indices.shape == (5,)


class TestBidirectionalDetection:
    def test_detects_symmetric_feature(self):
        acts = torch.zeros(100, 4)
        acts[:50, 0] = 1.0
        acts[50:, 0] = -1.0
        assert detect_bidirectional_feature(acts, feature_idx=0) == True

    def test_unidirectional_feature(self):
        acts = torch.zeros(100, 4)
        acts[:50, 0] = 1.0
        assert detect_bidirectional_feature(acts, feature_idx=0) == False

    def test_dead_feature(self):
        acts = torch.zeros(100, 4)
        assert detect_bidirectional_feature(acts, feature_idx=0) == False

    def test_detection_threshold(self):
        acts = torch.zeros(100, 4)
        acts[:90, 0] = 1.0
        acts[90:, 0] = -1.0
        assert detect_bidirectional_feature(acts, feature_idx=0, ratio_threshold=0.05) == True
        assert detect_bidirectional_feature(acts, feature_idx=0, ratio_threshold=0.2) == False


class TestFeatureStatistics:
    def test_activation_frequency(self):
        acts = torch.zeros(10, 4)
        acts[:5, 0] = 1.0
        stats = compute_feature_statistics(acts)
        assert stats["activation_frequency"][0].item() == pytest.approx(0.5, abs=0.01)

    def test_mean_activation(self):
        acts = torch.ones(10, 4) * 2.0
        stats = compute_feature_statistics(acts)
        assert stats["mean_activation"][0].item() == pytest.approx(2.0)

    def test_output_keys(self):
        acts = torch.randn(32, 64)
        stats = compute_feature_statistics(acts)
        assert "activation_frequency" in stats
        assert "mean_activation" in stats
        assert "mean_abs_activation" in stats
