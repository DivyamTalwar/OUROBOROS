import math

import torch
from torch import nn


def init_gpt_weights(model: nn.Module, config) -> None:
    """Initialize weights once while preserving explicitly initialized beta gates."""

    embedding_std = float(getattr(config, "embedding_init_std", 0.02))
    hidden_std = float(getattr(config, "hidden_init_std_factor", 0.5)) / math.sqrt(
        int(config.hidden_size)
    )
    output_std = hidden_std / math.sqrt(int(config.num_hidden_layers))
    initialized = set()

    with torch.no_grad():
        for name, module in model.named_modules():
            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.Tensor) and id(weight) not in initialized:
                if isinstance(module, nn.Embedding):
                    weight.normal_(mean=0.0, std=embedding_std)
                elif isinstance(module, nn.Linear):
                    std = output_std if name.endswith("c_proj") else hidden_std
                    weight.normal_(mean=0.0, std=std)
                elif isinstance(module, nn.LayerNorm):
                    weight.fill_(1.0)
                initialized.add(id(weight))

            bias = getattr(module, "bias", None)
            is_beta_gate = name.endswith(".beta") or name.endswith(".beta_out")
            if isinstance(bias, torch.Tensor) and not is_beta_gate:
                bias.zero_()
