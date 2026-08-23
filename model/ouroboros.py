import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Any
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel

from .rmsnorm import RMSNorm
from .kv_shift import ShiftLinear
from .cache import OuroborosCache, OuroborosLayerCache
from .init_utils import init_gpt_weights
from .pydantic_config import validate_pretrained_config_kwargs
from .rotary import Rotary, apply_rotary_emb
from .geometric import geometric_update


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p) - math.log(1.0 - p)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.use_k_shift = getattr(config, "use_k_shift", False)
        self.use_v_shift = getattr(config, "use_v_shift", False)
        self.c_q = nn.Linear(self.hidden_size, self.n_head * self.head_dim, bias=False)
        if self.use_k_shift:
            self.c_k = ShiftLinear(self.hidden_size, self.n_head * self.head_dim, self.n_head, bias=False)
        else:
            self.c_k = nn.Linear(self.hidden_size, self.n_head * self.head_dim, bias=False)
        if self.use_v_shift:
            self.c_v = ShiftLinear(self.hidden_size, self.n_head * self.head_dim, self.n_head, bias=False)
        else:
            self.c_v = nn.Linear(self.hidden_size, self.n_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_head * self.head_dim, self.hidden_size, bias=False)
        with torch.no_grad():
            factor = getattr(config, "hidden_init_std_factor", 0.5)
            std = factor / math.sqrt(config.hidden_size) / math.sqrt(config.num_hidden_layers)
            self.c_proj.weight.normal_(mean=0.0, std=std)
        rope_ratio = float(getattr(config, "rope_ratio", 1.0))
        self.rotary = Rotary(self.head_dim, base=getattr(config, "rope_base", 10000.0), rope_ratio=rope_ratio)
        self.using_groupnorm = config.using_groupnorm
        # QK RMSNorm (learnable) flag and layers
        self.use_qk_rmsnorm = getattr(config, "use_qk_rmsnorm", True)
        if self.use_qk_rmsnorm:
            self.q_rms = RMSNorm(self.head_dim, eps=1e-5, elementwise_affine=True)
            self.k_rms = RMSNorm(self.head_dim, eps=1e-5, elementwise_affine=True)
        if self.using_groupnorm:
            # Apply RMSNorm to each head's output dimension
            self.subln = RMSNorm(self.head_dim, eps=1e-5, elementwise_affine=True)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: OuroborosLayerCache | None = None,
        use_cache: bool = False,
    ):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (hidden_size)
        past_length = cache.sequence_length if cache is not None else 0
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        if self.use_k_shift:
            key_result = self.c_k(
                x,
                None if cache is None else cache.key_shift_state,
                use_cache=use_cache,
            )
            if use_cache:
                k, key_shift_state = key_result
            else:
                k, key_shift_state = key_result, None
            k = k.view(B, T, self.n_head, self.head_dim)
        else:
            k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
            key_shift_state = None
        if self.use_v_shift:
            value_result = self.c_v(
                x,
                None if cache is None else cache.value_shift_state,
                use_cache=use_cache,
            )
            if use_cache:
                v, value_shift_state = value_result
            else:
                v, value_shift_state = value_result, None
            v = v.view(B, T, self.n_head, self.head_dim)
        else:
            v = self.c_v(x).view(B, T, self.n_head, self.head_dim)
            value_shift_state = None
        cos, sin = self.rotary(q, position_offset=past_length)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if self.use_qk_rmsnorm:
            q = self.q_rms(q)
            k = self.k_rms(k)
        current_keys = k.transpose(1, 2)
        current_values = v.transpose(1, 2)
        if cache is not None:
            if cache.keys.shape[:2] != current_keys.shape[:2] or cache.keys.shape[-1] != self.head_dim:
                raise ValueError("attention cache shape does not match this layer")
            if cache.keys.device != x.device or cache.keys.dtype != current_keys.dtype:
                raise ValueError("attention cache must match input device and projected dtype")
            keys = torch.cat((cache.keys, current_keys), dim=-2)
            values = torch.cat((cache.values, current_values), dim=-2)
            query_positions = torch.arange(past_length, past_length + T, device=x.device)
            key_positions = torch.arange(keys.shape[-2], device=x.device)
            causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                keys,
                values,
                attn_mask=causal_mask,
                is_causal=False,
            )
        else:
            keys, values = current_keys, current_values
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), keys, values, is_causal=True
            )

        if self.using_groupnorm:
            y = self.subln(y)

        y = y.transpose(1, 2).contiguous().reshape(B, T, self.n_head * self.head_dim)
        y = self.c_proj(y)
        if not use_cache:
            return y
        return y, OuroborosLayerCache(
            keys=keys.detach(),
            values=values.detach(),
            key_shift_state=key_shift_state,
            value_shift_state=value_shift_state,
        )


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Calculate the floored hidden dimension size
        hidden_dim = math.floor(8 / 3 * config.hidden_size)

        # Split the linear projection into two parts for SwiGLU
        self.c_fc1 = nn.Linear(config.hidden_size, hidden_dim, bias=False)
        self.c_fc2 = nn.Linear(config.hidden_size, hidden_dim, bias=False)

        # Output projection
        self.c_proj = nn.Linear(hidden_dim, config.hidden_size, bias=False)
        # initialize MLP output proj with reduced std: factor/sqrt(hidden_size)/sqrt(layers)
        with torch.no_grad():
            factor = getattr(config, "hidden_init_std_factor", 0.5)
            std = factor / math.sqrt(config.hidden_size) / math.sqrt(config.num_hidden_layers)
            self.c_proj.weight.normal_(mean=0.0, std=std)

    def forward(self, x):
        # Apply the first linear layer to produce two projections
        x1 = self.c_fc1(x)
        x2 = self.c_fc2(x)

        # Apply the SwiGLU gating: SILU on one projection, and gate with the other
        x = F.silu(x1) * x2

        # Apply the final output projection
        x = self.c_proj(x)
        return x


class OuroborosResidual(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = int(config.hidden_size)

        self.k_eps = float(getattr(config, "ouroboros_k_eps", 1e-6))
        self.v_sigmoid = bool(getattr(config, "ouroboros_v_sigmoid", True))
        self.v_sigmoid_scale = float(getattr(config, "ouroboros_v_sigmoid_scale", 4.0))
        self.v_constant = bool(getattr(config, "ouroboros_v_constant", False))
        self.v_constant_value = float(getattr(config, "ouroboros_v_constant_value", 2.0))

        self.beta_single_linear = bool(getattr(config, "ouroboros_beta_single_linear", True))
        if self.beta_single_linear:
            self.beta = nn.Linear(hidden_size, 1, bias=True)
        else:
            beta_hidden_size = int(getattr(config, "ouroboros_beta_hidden_size", 128))
            if beta_hidden_size <= 0:
                raise ValueError("ouroboros_beta_hidden_size must be positive.")
            self.beta_in = nn.Linear(hidden_size, beta_hidden_size, bias=False)
            self.beta_out = nn.Linear(beta_hidden_size, 1, bias=True)

        self.v_proj = nn.Linear(hidden_size, 1, bias=True)

        beta_init = min(max(float(getattr(config, "ouroboros_beta_init", 0.0)), 0.0), 2.0)
        with torch.no_grad():
            beta_bias = _logit(beta_init / 2.0)
            if self.beta_single_linear:
                self.beta.bias.fill_(beta_bias)
            else:
                self.beta_out.bias.fill_(beta_bias)

    def _components(self, x, k_in, context):
        k = F.normalize(k_in, p=2, dim=-1, eps=self.k_eps)
        if self.beta_single_linear:
            beta_logits = self.beta(context).float()
        else:
            beta_logits = self.beta_out(torch.tanh(self.beta_in(context))).float()
        beta = 2.0 * torch.sigmoid(beta_logits)

        projection = torch.sum(k * x, dim=-1, keepdim=True, dtype=torch.float32)
        if self.v_constant:
            target = torch.full_like(projection, self.v_constant_value)
        else:
            target = self.v_proj(x)
            if self.v_sigmoid:
                target = torch.sigmoid(target) * self.v_sigmoid_scale
        delta = (beta * (target - projection)).to(dtype=x.dtype)
        return k, beta, target, projection, delta

    @staticmethod
    def _diagnostics(x, output, k, beta, target, projection):
        with torch.no_grad():
            post_projection = torch.sum(
                k * output, dim=-1, keepdim=True, dtype=torch.float32
            )
            return {
                "beta_mean": float(beta.mean().item()),
                "beta_min": float(beta.min().item()),
                "beta_max": float(beta.max().item()),
                "axis_gain_abs_max": float((1.0 - beta).abs().max().item()),
                "projection_error_before_mean": float(
                    (target.float() - projection).abs().mean().item()
                ),
                "projection_error_after_mean": float(
                    (target.float() - post_projection).abs().mean().item()
                ),
                "update_norm_mean": float(
                    (output.float() - x.float()).norm(dim=-1).mean().item()
                ),
            }

    def forward(
        self,
        x: torch.Tensor,
        *,
        k_in: torch.Tensor,
        context: torch.Tensor,
        return_diagnostics: bool = False,
    ):
        k, beta, target, projection, delta = self._components(x, k_in, context)
        output = geometric_update(x, k, delta)
        if not return_diagnostics:
            return output
        return output, self._diagnostics(x, output, k, beta, target, projection)


class OuroborosBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
        self.ouroboros_attn = OuroborosResidual(config)
        self.ouroboros_mlp = OuroborosResidual(config)
        self.ln_1 = RMSNorm(config.hidden_size)
        self.ln_2 = RMSNorm(config.hidden_size)
        self.collect_diagnostics = bool(
            getattr(config, "ouroboros_collect_diagnostics", False)
        )
        self.last_diagnostics = {}

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: OuroborosLayerCache | None = None,
        use_cache: bool = False,
    ):
        x_norm = self.ln_1(x)
        attention_result = self.attn(x_norm, cache=cache, use_cache=use_cache)
        if use_cache:
            k_attn, next_cache = attention_result
        else:
            k_attn, next_cache = attention_result, None
        if self.collect_diagnostics:
            x, attn_diagnostics = self.ouroboros_attn(
                x, k_in=k_attn, context=x_norm, return_diagnostics=True
            )
        else:
            x = self.ouroboros_attn(x, k_in=k_attn, context=x_norm)

        x_norm = self.ln_2(x)
        k_mlp = self.mlp(x_norm)
        if self.collect_diagnostics:
            x, mlp_diagnostics = self.ouroboros_mlp(
                x, k_in=k_mlp, context=x_norm, return_diagnostics=True
            )
            self.last_diagnostics = {
                "attention": attn_diagnostics,
                "mlp": mlp_diagnostics,
            }
        else:
            x = self.ouroboros_mlp(x, k_in=k_mlp, context=x_norm)
        if not use_cache:
            return x
        return x, next_cache

@dataclass
class OuroborosConfig(PretrainedConfig):
    model_type = "ouroboros"
    vocab_size: int = 50304
    num_hidden_layers: int = 12
    num_attention_heads: int = 6
    hidden_size: int = 768
    head_dim: int = 128
    block_size: int = 1024  # Maximum sequence length
    bias: bool = False  # Use bias in all linear layers
    dropout: float = 0.0  # Dropout rate
    scale_attn_by_inverse_layer_idx: bool = False
    using_groupnorm: bool = False
    use_qk_rmsnorm: bool = True
    use_k_shift: bool = False
    use_v_shift: bool = False
    rope_ratio: float = 1.0
    # Embedding init std (normal init for tied token embedding / LM head)
    embedding_init_std: float = 0.02
    # Factor for hidden (>=2D) param init; actual std = factor / sqrt(hidden_size)
    hidden_init_std_factor: float = 0.5
    # OUROBOROS geometric residual parameters
    ouroboros_k_eps: float = 1e-6
    ouroboros_beta_hidden_size: int = 128
    ouroboros_beta_single_linear: bool = True
    ouroboros_v_sigmoid: bool = True
    ouroboros_v_sigmoid_scale: float = 4.0
    ouroboros_v_constant: bool = False
    ouroboros_v_constant_value: float = 2.0
    ouroboros_collect_diagnostics: bool = False
    # Initialize beta; clamped to [0, 2]. Use 1.0 by default for baseline comparability.
    ouroboros_beta_init: float = 1.0

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**validate_pretrained_config_kwargs(type(self), kwargs))


class OuroborosModel(PreTrainedModel):
    config_class = OuroborosConfig
    base_model_prefix = "ouroboros"
    supports_gradient_checkpointing = True

    def __init__(self, config):
        if not isinstance(self, PreTrainedModel):
            super().__init__()
        else:
            super().__init__(config)
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.hidden_size),
                h=nn.ModuleList([OuroborosBlock(config) for _ in range(config.num_hidden_layers)]),
            )
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # weight tying between token embedding and LM head
        self.transformer.wte.weight = self.lm_head.weight
        # Final RMSNorm defined in the network
        self.ln_f = RMSNorm(config.hidden_size)
        init_gpt_weights(self, config)

    def forward(
        self,
        idx,
        targets=None,
        return_logits=True,
        output_all_seq=False,
        *,
        past_key_values: OuroborosCache | None = None,
        use_cache: bool = False,
    ):
        if idx.ndim != 2:
            raise ValueError("idx must have shape (batch, sequence)")
        if idx.size(1) == 0:
            raise ValueError("idx must contain at least one token")
        if use_cache and self.training:
            raise RuntimeError("KV caching is inference-only; call model.eval() first")
        if use_cache and targets is not None:
            raise ValueError("targets are not supported when use_cache=True")
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True")
        if past_key_values is not None and len(past_key_values) != len(self.transformer.h):
            raise ValueError("past_key_values must contain one entry per decoder layer")
        past_length = 0 if past_key_values is None else past_key_values[0].sequence_length
        if past_key_values is not None and any(
            layer.sequence_length != past_length for layer in past_key_values
        ):
            raise ValueError("all layer caches must have the same sequence length")
        total_length = past_length + idx.size(1)
        if total_length > self.config.block_size:
            raise ValueError(
                f"cached sequence length {total_length} exceeds block_size {self.config.block_size}"
            )
        x = self.transformer.wte(idx)  # token embeddings of shape (b, t, hidden_size)
        next_key_values = []
        for layer_index, block in enumerate(self.transformer.h):
            layer_cache = None if past_key_values is None else past_key_values[layer_index]
            block_result = block(x, cache=layer_cache, use_cache=use_cache)
            if use_cache:
                x, next_cache = block_result
                next_key_values.append(next_cache)
            else:
                x = block_result
        x = self.ln_f(x)

        logits_scale = 1.0
        if getattr(self.config, "mup", False):
            logits_scale = float(getattr(self.config, "hidden_size_base", 1024)) / float(self.config.hidden_size)

        if targets is not None:
            logits = self.lm_head(x)
            logits = logits.float()  # use tf32/fp32 for logits
            logits = logits * logits_scale
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        elif output_all_seq:
            logits = self.lm_head(x[:, :, :])
            logits = logits * logits_scale
            loss = None
        else:
            logits = self.lm_head(x[:, [-1], :])
            logits = logits.float()  # use tf32/fp32 for logits
            logits = logits * logits_scale
            loss = None

        if not return_logits:
            logits = None

        if not use_cache:
            return logits, loss
        return logits, loss, tuple(next_key_values)

    @torch.inference_mode()
    def generate_tokens(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Generate tokens with an exact dynamic KV cache or a reference path."""

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if idx.ndim != 2 or idx.shape[1] == 0:
            raise ValueError("idx must have shape (batch, non-empty sequence)")
        if idx.shape[1] + max_new_tokens > self.config.block_size:
            raise ValueError("prompt plus generated tokens exceeds block_size")

        was_training = self.training
        self.eval()
        try:
            output = idx
            cache = None
            logits = None
            if use_cache:
                logits, _, cache = self(output, use_cache=True)
            for _ in range(max_new_tokens):
                if not use_cache:
                    logits, _ = self(output)
                next_logits = logits[:, -1, :] if logits.shape[1] > 1 else logits[:, 0, :]
                if top_k is not None:
                    values, _ = torch.topk(next_logits, min(top_k, next_logits.shape[-1]))
                    next_logits = next_logits.masked_fill(
                        next_logits < values[:, [-1]], float("-inf")
                    )
                if temperature == 0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    probabilities = F.softmax(next_logits / temperature, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1)
                output = torch.cat((output, next_token), dim=1)
                if use_cache:
                    logits, _, cache = self(
                        next_token,
                        past_key_values=cache,
                        use_cache=True,
                    )
            return output
        finally:
            self.train(was_training)

    def get_residual_diagnostics(self):
        """Return per-layer metrics from the most recent instrumented forward pass."""

        if not getattr(self.config, "ouroboros_collect_diagnostics", False):
            raise RuntimeError(
                "set ouroboros_collect_diagnostics=True before model construction"
            )
        return [
            {"layer": index, **block.last_diagnostics}
            for index, block in enumerate(self.transformer.h)
        ]

    def crop_block_size(self, block_size):
        """Decrease the configured maximum sequence length."""
        block_size = int(block_size)
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if block_size > self.config.block_size:
            raise ValueError("crop_block_size cannot increase the configured block size")
        self.config.block_size = block_size

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """Estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS."""
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = (
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.hidden_size // cfg.num_attention_heads,
            cfg.block_size,
        )
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        flops_achieved = flops_per_iter * (1.0 / dt)
        flops_promised = 312e12
        mfu = flops_achieved / flops_promised
        return mfu

    def get_num_params(self, non_embedding=True):
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    def save_pretrained(self, save_directory):
        self.config.save_pretrained(save_directory)
        super().save_pretrained(save_directory, safe_serialization=False)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        config = kwargs.pop("config", None)
        if config is None:
            config = cls.config_class.from_pretrained(pretrained_model_name_or_path, **kwargs)
        model = super().from_pretrained(pretrained_model_name_or_path, config=config, *model_args, **kwargs)
        return model
