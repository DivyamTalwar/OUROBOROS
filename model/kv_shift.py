import torch
from torch import nn


class ShiftLinear(nn.Linear):
    """Causal one-token shift followed by a linear projection.

    Streaming inference may pass the previous final input token as ``cache``.
    This preserves exact one-token-shift semantics across decode calls.
    """

    def __init__(self, in_features, out_features, num_heads, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        if num_heads <= 0 or out_features % num_heads:
            raise ValueError("out_features must be divisible by num_heads")
        self.num_heads = int(num_heads)

    def forward(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
        *,
        use_cache: bool = False,
    ):
        if x.ndim != 3:
            raise ValueError("ShiftLinear expects (batch, sequence, features)")
        if x.shape[1] == 0:
            raise ValueError("ShiftLinear requires at least one sequence element")
        if cache is not None:
            expected = (x.shape[0], 1, x.shape[2])
            if tuple(cache.shape) != expected:
                raise ValueError(f"ShiftLinear cache must have shape {expected}")
            if cache.device != x.device or cache.dtype != x.dtype:
                raise ValueError("ShiftLinear cache must match input device and dtype")
            shifted = torch.cat((cache, x[:, :-1]), dim=1)
        else:
            shifted = torch.zeros_like(x)
            shifted[:, 1:] = x[:, :-1]
        output = super().forward(shifted)
        if not use_cache:
            return output
        return output, x[:, -1:].detach()
