"""Steering methods for model interventions.

Implements Difference-in-Means (DiM) and activation manipulation utilities
as described in Appendix D of the AbsTopK paper.
"""
import torch


def compute_dim(
    positive_activations: torch.Tensor,
    negative_activations: torch.Tensor,
    normalize: bool = False,
) -> torch.Tensor:
    """Compute the Difference-in-Means (DiM) steering vector.

    d = mean(positive_activations) - mean(negative_activations)

    Args:
        positive_activations: Activations from positive examples, shape (N_pos, dim)
        negative_activations: Activations from negative examples, shape (N_neg, dim)
        normalize: If True, normalize the direction to unit norm

    Returns:
        Steering vector of shape (dim,)
    """
    dim = positive_activations.mean(dim=0) - negative_activations.mean(dim=0)
    if normalize:
        dim = dim / (dim.norm() + 1e-10)
    return dim


def activation_addition(
    x: torch.Tensor,
    direction: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Steer activations by adding a scaled direction vector.

    Paper equation: x' = alpha * d + x

    Args:
        x: Activations to steer, shape (batch, dim) or (dim,)
        direction: Steering direction, shape (dim,)
        alpha: Steering strength

    Returns:
        Steered activations with same shape as x
    """
    return alpha * direction + x


def directional_ablation(
    x: torch.Tensor,
    direction: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Remove the component of x along a direction via projection.

    Paper equation: x' = x - alpha * (d d^T / ||d||^2) x

    Args:
        x: Activations to ablate, shape (batch, dim) or (dim,)
        direction: Direction to ablate, shape (dim,)
        alpha: Ablation strength (1.0 = full removal)

    Returns:
        Ablated activations with same shape as x
    """
    direction_norm_sq = (direction ** 2).sum()
    projection_coeff = (x @ direction) / (direction_norm_sq + 1e-10)
    return x - alpha * projection_coeff.unsqueeze(-1) * direction


def latent_clamping(
    sae,
    x: torch.Tensor,
    feature_idx: int | list[int],
    clamp_value: float,
) -> torch.Tensor:
    """Clamp SAE latent features to a fixed value and reconstruct.

    Paper description (Appendix D): Replace z_i with constant c,
    then reconstruct x' = W_dec @ z_clamped + b_dec.

    Args:
        sae: Trained SAE model with forward() and W_dec, b_dec attributes
        x: Input activations, shape (batch, act_size)
        feature_idx: Feature index or list of indices to clamp
        clamp_value: Value to set clamped features to

    Returns:
        Reconstructed activations after clamping, shape (batch, act_size)
    """
    output = sae(x)
    acts = output["feature_acts"].clone()
    if isinstance(feature_idx, int):
        acts[:, feature_idx] = clamp_value
    else:
        for idx in feature_idx:
            acts[:, idx] = clamp_value
    return acts @ sae.W_dec + sae.b_dec
