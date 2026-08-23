"""Run a matched-backbone geometric/additive control and emit a JSON receipt."""

import argparse
import json
from pathlib import Path

from model.control_lab import PairedControlSpec, run_paired_control


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("paired-control.json"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    receipt = run_paired_control(
        PairedControlSpec(
            seed=args.seed,
            steps=args.steps,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            learning_rate=args.learning_rate,
            device=args.device,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
