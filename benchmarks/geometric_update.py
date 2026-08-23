"""Profile literal and allocation-aware geometric residual updates."""

import argparse
import time

import torch

from model.geometric import geometric_update, reference_geometric_update


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def profile(function, values, iterations):
    device = values[0].device
    with torch.inference_mode():
        for _ in range(20):
            function(*values)
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iterations):
            function(*values)
    synchronize(device)
    latency = (time.perf_counter() - started) * 1000 / iterations
    peak = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else None
    )
    return latency, peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()

    device = torch.device(args.device)
    shape = (args.batch_size, args.sequence_length, args.hidden_size)
    values = (
        torch.randn(shape, device=device),
        torch.randn(shape, device=device),
        torch.randn(shape[:-1] + (1,), device=device),
    )
    for name, function in (
        ("literal", reference_geometric_update),
        ("addcmul", geometric_update),
    ):
        latency, peak = profile(function, values, args.iterations)
        peak_text = f", peak_allocated={peak:.1f} MiB" if peak is not None else ""
        print(f"{name}: {latency:.3f} ms/iteration{peak_text}")


if __name__ == "__main__":
    main()
