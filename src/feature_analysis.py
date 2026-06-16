"""Feature analysis utilities for SAE interpretability.

Functions for analyzing SAE features: top activating examples,
bidirectional detection, and feature statistics.
"""
import torch
from typing import Tuple


def top_activating_examples(
    activations: torch.Tensor,
    feature_idx: int,
    k: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find the top-k examples with highest positive activation for a feature.

    Args:
        activations: Feature activations, shape (num_samples, num_features)
        feature_idx: Index of the feature to analyze
        k: Number of top examples to return

    Returns:
        Tuple of (indices, values) each of shape (k,)
    """
    values, indices = activations[:, feature_idx].topk(k)
    return indices, values


def top_negative_activating_examples(
    activations: torch.Tensor,
    feature_idx: int,
    k: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find the top-k examples with most negative activation for a feature.

    Args:
        activations: Feature activations, shape (num_samples, num_features)
        feature_idx: Index of the feature to analyze
        k: Number of top examples to return

    Returns:
        Tuple of (indices, values) each of shape (k,)
    """
    values, indices = activations[:, feature_idx].topk(k, largest=False)
    return indices, values


def detect_bidirectional_feature(
    activations: torch.Tensor,
    feature_idx: int,
    ratio_threshold: float = 0.1,
) -> bool:
    """Detect whether a feature has bidirectional (both positive and negative) activations.

    A feature is considered bidirectional if the ratio of the minority sign count
    to the total active count exceeds ratio_threshold.

    Args:
        activations: Feature activations, shape (num_samples, num_features)
        feature_idx: Index of the feature to check
        ratio_threshold: Minimum ratio of minority sign to total active for bidirectionality

    Returns:
        True if the feature is bidirectional
    """
    pos_count = (activations[:, feature_idx] > 0).sum().float()
    neg_count = (activations[:, feature_idx] < 0).sum().float()
    total = pos_count + neg_count
    if total == 0:
        return False
    return (torch.minimum(pos_count, neg_count) / total).item() > ratio_threshold


def compute_feature_statistics(activations: torch.Tensor) -> dict:
    """Compute per-feature statistics from activation tensor.

    Args:
        activations: Feature activations, shape (num_samples, num_features)

    Returns:
        Dict with per-feature statistics tensors
    """
    num_samples = activations.shape[0]
    activation_frequency = (activations != 0).float().sum(dim=0) / num_samples
    mean_activation = activations.mean(dim=0)
    mean_abs_activation = activations.abs().mean(dim=0)

    return {
        "activation_frequency": activation_frequency,
        "mean_activation": mean_activation,
        "mean_abs_activation": mean_abs_activation,
    }


FEATURE_CATEGORIZATION_PROMPT = """\
We study neurons with positive and negative activations.
You are given two sets of short documents:
POSITIVE: neuron has large positive activation.
NEGATIVE: neuron has large negative activation.

In each document, the activating span is marked as << ... >>.

Tasks:
1. In one short clause, describe what the POSITIVE examples have in common.
2. In one short clause, describe what the NEGATIVE examples have in common.
3. Answer three yes/no questions:
   - Is the POSITIVE side semantically meaningful and consistent?
   - Is the NEGATIVE side semantically meaningful and consistent?
   - Do the POSITIVE and NEGATIVE sides express opposite meanings?
4. Choose exactly one label:
   DOUBLE_SIDED_OPPOSITE
   DOUBLE_SIDED_NONOPPOSITE
   SINGLE_SIDED
   NO_CLEAR_MEANING

Keep answers as short as possible and focus on recurring semantics, not individual words.\
"""
