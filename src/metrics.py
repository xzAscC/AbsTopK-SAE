"""Standalone evaluation metrics for SAE experiments."""
import torch


def compute_mse(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    """Compute mean squared error between original and reconstructed tensors.

    Args:
        x: Original tensor of shape (batch_size, dim)
        x_hat: Reconstructed tensor of shape (batch_size, dim)

    Returns:
        float: Mean squared error
    """
    return (x_hat.float() - x.float()).pow(2).mean().item()


def compute_nmse(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    """Compute normalized mean squared error.

    nMSE = ||x - x_hat||_2^2 / ||x||_2^2 per-sample, then averaged.

    Args:
        x: Original tensor of shape (batch_size, dim)
        x_hat: Reconstructed tensor of shape (batch_size, dim)

    Returns:
        float: Normalized mean squared error
    """
    per_sample_mse = (x - x_hat).pow(2).sum(dim=-1)
    per_sample_norm = x.pow(2).sum(dim=-1)
    per_sample_nmse = per_sample_mse / (per_sample_norm + 1e-10)
    return per_sample_nmse.mean().item()


def compute_loss_recovered_score(h_orig: float, h_star: float, h_zero: float) -> float:
    """Compute loss recovered score.

    Score = (h_star - h_zero) / (h_orig - h_zero)
    Values closer to 1.0 indicate better preservation.

    Args:
        h_orig: Cross-entropy of original model
        h_star: Cross-entropy after SAE substitution
        h_zero: Cross-entropy under zero-ablation

    Returns:
        float: Loss recovered score in [0, 1] (approximately)
    """
    return (h_star - h_zero) / (h_orig - h_zero + 1e-10)


def compute_scr_score(a_abl: float, a_base: float, a_oracle: float) -> float:
    """Compute Spurious Correlation Removal score.

    S_SHIFT = (A_abl - A_base) / (A_oracle - A_base)

    Args:
        a_abl: Probe accuracy after SAE feature ablation
        a_base: Baseline accuracy before ablation
        a_oracle: Skyline accuracy from oracle probe

    Returns:
        float: SCR score, higher is better
    """
    return (a_abl - a_base) / (a_oracle - a_base + 1e-10)


def compute_tpp_score(
    same_class_deltas: list[float],
    diff_class_deltas: list[float],
) -> float:
    """Compute Targeted Probe Perturbation score.

    S_TPP = E[ΔA when i=j] - E[ΔA when i≠j]

    Args:
        same_class_deltas: Accuracy changes when ablating same-class latents
        diff_class_deltas: Accuracy changes when ablating different-class latents

    Returns:
        float: TPP score, higher is better
    """
    import statistics
    mean_same = statistics.mean(same_class_deltas)
    mean_diff = statistics.mean(diff_class_deltas)
    return mean_same - mean_diff
