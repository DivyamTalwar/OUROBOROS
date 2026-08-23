from dataclasses import fields


_POSITIVE_FIELDS = (
    "vocab_size",
    "num_hidden_layers",
    "num_attention_heads",
    "hidden_size",
    "head_dim",
    "block_size",
)


def validate_pretrained_config_kwargs(config_cls, kwargs):
    """Materialize dataclass defaults and validate OUROBOROS dimensions.

    Unknown values are preserved for Hugging Face PretrainedConfig compatibility.
    """

    supplied = dict(kwargs)
    values = {
        field.name: supplied.pop(field.name, getattr(config_cls, field.name))
        for field in fields(config_cls)
    }
    values.update(supplied)

    for name in _POSITIVE_FIELDS:
        if int(values[name]) <= 0:
            raise ValueError(f"{name} must be positive")
    if int(values["hidden_size"]) != int(values["num_attention_heads"]) * int(values["head_dim"]):
        raise ValueError("hidden_size must equal num_attention_heads * head_dim")
    if float(values["ouroboros_k_eps"]) <= 0:
        raise ValueError("ouroboros_k_eps must be positive")
    if values["ouroboros_residual_mode"] not in {"geometric", "additive"}:
        raise ValueError(
            "ouroboros_residual_mode must be either 'geometric' or 'additive'"
        )
    return values
