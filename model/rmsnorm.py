import torch
from torch import nn


class RMSNorm(nn.Module):
    """Numerically stable root-mean-square normalization."""

    def __init__(self, dim: int, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.eps = float(eps)
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normalized = (x.float() * scale).to(dtype=x.dtype)
        return normalized if self.weight is None else normalized * self.weight
