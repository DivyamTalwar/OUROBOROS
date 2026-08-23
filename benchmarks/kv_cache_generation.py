"""Compare exact cached and full-prefix autoregressive decoding."""

import argparse
import time

import torch

from model import OuroborosConfig, OuroborosModel


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def profile(model, prompt, new_tokens, use_cache, iterations):
    for _ in range(2):
        model.generate_tokens(prompt, new_tokens, use_cache=use_cache)
    synchronize(prompt.device)
    started = time.perf_counter()
    for _ in range(iterations):
        model.generate_tokens(prompt, new_tokens, use_cache=use_cache)
    synchronize(prompt.device)
    return (time.perf_counter() - started) * 1000 / iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prompt-length", type=int, default=64)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()

    device = torch.device(args.device)
    config = OuroborosConfig(
        vocab_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        hidden_size=128,
        head_dim=32,
        block_size=args.prompt_length + args.new_tokens,
    )
    model = OuroborosModel(config).to(device).eval()
    prompt = torch.randint(0, config.vocab_size, (1, args.prompt_length), device=device)
    for use_cache in (False, True):
        latency = profile(model, prompt, args.new_tokens, use_cache, args.iterations)
        label = "dynamic-cache" if use_cache else "full-prefix"
        print(f"{label}: {latency:.3f} ms/generation")


if __name__ == "__main__":
    main()
