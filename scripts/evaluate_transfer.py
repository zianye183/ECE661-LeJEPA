"""Evaluate a saved SSL encoder on a different CIFAR dataset using frozen features.

Example from the repository root:
    python scripts/evaluate_transfer.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from sslbench.data import NUM_CLASSES, eval_datasets
from sslbench.eval import evaluate
from sslbench.methods import build_method
from sslbench.utils import pick_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="exp2/lejepa/cifar10/lambda_0.05/s0/last.pt",
        help="Path to the pretrained model checkpoint.",
    )
    parser.add_argument(
        "--target",
        choices=sorted(NUM_CLASSES),
        default="cifar100",
        help="Dataset used for frozen-feature evaluation.",
    )
    parser.add_argument(
        "--output",
        default="results/transfer/cifar10-to-cifar100/lejepa_s0.json",
        help="Where to save the evaluation metrics.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Evaluation device.",
    )
    return parser.parse_args()


def main() -> dict:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    pretrained_dataset = cfg["data"]["dataset"]
    if args.target == pretrained_dataset:
        raise ValueError(
            f"Target dataset {args.target!r} matches the pretraining dataset; "
            "choose a different target to measure transfer."
        )

    # Keep the pretrained encoder and method configuration; only use the target
    # dataset's evaluation data and normalization statistics.
    cfg["data"]["dataset"] = args.target
    device = pick_device(args.device)
    model = build_method(cfg).to(device)
    model.load_state_dict(checkpoint["model"])

    train_ds, test_ds = eval_datasets(cfg)
    metrics = evaluate(
        model=model,
        train_ds=train_ds,
        test_ds=test_ds,
        num_classes=NUM_CLASSES[args.target],
        cfg_eval=cfg["eval"],
        device=device,
        num_workers=cfg["data"]["num_workers"],
    )

    result = {
        "method": cfg["method"]["name"],
        "pretrained_on": pretrained_dataset,
        "evaluated_on": args.target,
        "seed": cfg["seed"],
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        **metrics,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")

    print(json.dumps(result, indent=2))
    print(f"\nSaved results to: {output_path}")
    return result


if __name__ == "__main__":
    main()
