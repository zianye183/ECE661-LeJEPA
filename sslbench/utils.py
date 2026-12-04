"""Config loading, seeding, devices, schedules and result files."""

from __future__ import annotations

import copy
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict with `override` merged into `base` recursively."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_override(text: str) -> dict:
    """Turn 'train.epochs=5' into {'train': {'epochs': 5}} (value parsed as YAML)."""
    if "=" not in text:
        raise ValueError(f"Override must look like key.sub=value, got {text!r}")
    dotted, raw = text.split("=", 1)
    value = yaml.safe_load(raw)
    result: dict = {}
    node = result
    keys = dotted.split(".")
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value
    return result


def load_config(method: str, extra_files: list[str] = (), overrides: list[str] = ()) -> dict:
    """shared.yaml <- methods/<method>.yaml <- extra files <- key=value overrides."""
    files = [REPO_ROOT / "configs" / "shared.yaml", REPO_ROOT / "configs" / "methods" / f"{method}.yaml"]
    files += [Path(f) for f in extra_files]
    cfg: dict = {}
    for path in files:
        with open(path) as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})
    for text in overrides:
        cfg = deep_merge(cfg, parse_override(text))
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(requested: str = "auto") -> torch.device:
    """Select a device; TPU backends are opt-in and never fall back silently."""
    if requested == "tpu":
        try:
            import torch_tpu  # noqa: F401 - registers the native TPU device backend
        except ImportError as exc:
            raise RuntimeError(
                "Native TPU execution requires torch_tpu. Install the course-compatible "
                "TorchTPU environment and retry."
            ) from exc
        device = torch.device("tpu")
        try:
            # Force backend initialization here so an absent TPU fails before training.
            torch.ones((), device=device).cpu()
        except Exception as exc:
            raise RuntimeError("TorchTPU is installed, but no TPU device is usable.") from exc
        return device
    if requested == "xla":
        try:
            import torch_xla.core.xla_model as xm
        except ImportError as exc:
            raise RuntimeError(
                "TPU execution requires a compatible PyTorch/XLA installation. "
                "Install the course-supported TPU environment and retry."
            ) from exc
        if os.environ.get("PJRT_DEVICE", "TPU").upper() != "TPU":
            raise RuntimeError("--device xla requires PJRT_DEVICE=TPU.")
        devices = xm.get_xla_supported_devices("TPU")
        if not devices:
            raise RuntimeError("PyTorch/XLA found no TPU devices; refusing to run on CPU.")
        return xm.xla_device()
    if requested not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError(f"Unknown device {requested!r}; choose auto, cpu, cuda, mps, tpu, or xla.")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return torch.device("cuda")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but no MPS device is available.")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def optimizer_step(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """Take an optimizer step, using the XLA runtime's step boundary when needed."""
    if device.type == "xla":
        import torch_xla.core.xla_model as xm

        xm.optimizer_step(optimizer)
    else:
        optimizer.step()


def autocast_available(device_type: str) -> bool:
    """Whether this PyTorch build/backend supports autocast for a device type."""
    try:
        return torch.amp.autocast_mode.is_autocast_available(device_type)
    except (AttributeError, RuntimeError):
        return device_type in ("cpu", "cuda")


def autocast_disabled(device_type: str):
    """Disable autocast only when the backend implements the autocast API."""
    if autocast_available(device_type):
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


def device_loader(loader, device: torch.device):
    """Prefetch batches onto XLA; leave other device loaders unchanged."""
    if device.type == "xla":
        from torch_xla.distributed.parallel_loader import MpDeviceLoader

        return MpDeviceLoader(loader, device)
    return loader


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    """LR multiplier: linear warmup to 1, then cosine decay to 0."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record) + "\n")
