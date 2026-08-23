"""Auditable implementations of the OUROBOROS elementwise update."""

import torch


def reference_geometric_update(
    x: torch.Tensor, k: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    """Literal reference: x + delta * k."""

    return x + delta * k


def geometric_update(
    x: torch.Tensor, k: torch.Tensor, delta: torch.Tensor
) -> torch.Tensor:
    """Use addcmul so the update is expressed as one elementwise operator."""

    return torch.addcmul(x, k, delta)
