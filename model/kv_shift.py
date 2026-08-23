import torch
from torch import nn


class ShiftLinear(nn.Linear):
    """Causal one-token shift followed by a linear projection.

    The optional cache argument is reserved for a future streaming cache. Passing
    a non-None cache fails explicitly rather than silently producing wrong states.
    """

    def __init__(self, in_features, out_features, num_heads, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        if num_heads <= 0 or out_features % num_heads:
            raise ValueError("out_features must be divisible by num_heads")
        self.num_heads = int(num_heads)

    def forward(self, x: torch.Tensor, cache=None) -> torch.Tensor:
        if cache is not None:
            raise NotImplementedError("streaming ShiftLinear cache is not implemented")
        if x.ndim != 3:
            raise ValueError("ShiftLinear expects (batch, sequence, features)")
        shifted = torch.zeros_like(x)
        shifted[:, 1:] = x[:, :-1]
        return super().forward(shifted)
