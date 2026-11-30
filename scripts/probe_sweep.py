"""Re-evaluate finished runs with a tuned linear probe (no retraining).

The default probe uses one fixed learning rate. Here the learning rate is chosen on a
class-balanced 10% validation split of the *train* set, then the probe is retrained on the
full train set and scored on test, so the test set is never used for selection. The same
procedure is applied to every method.

  python scripts/probe_sweep.py runs/exp2/*/*/s* runs/exp1_e800/*/*/s* --out results/probe_sweep
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sslbench.data import NUM_CLASSES, class_balanced_indices, eval_datasets  # noqa: E402
from sslbench.eval import extract_features, linear_probe  # noqa: E402
from sslbench.methods import build_method  # noqa: E402
from sslbench.utils import pick_device, write_json  # noqa: E402

LRS = [0.01, 0.03, 0.1, 0.3, 1.0]


def sweep_run(run_dir: Path, out_root: Path, data_root: str, epochs: int, num_workers: int, device) -> dict:
    ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    cfg["data"]["root"], cfg["data"]["num_workers"] = data_root, num_workers
    model = build_method(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    train_ds, test_ds = eval_datasets(cfg)
    train_f, train_y = extract_features(model, train_ds, device, num_workers=num_workers)
    test_f, test_y = extract_features(model, test_ds, device, num_workers=num_workers)
    num_classes = NUM_CLASSES[cfg["data"]["dataset"]]

    val_idx = torch.as_tensor(class_balanced_indices(train_y.numpy(), 0.1, seed=1))
    fit_mask = torch.ones(len(train_y), dtype=torch.bool)
    fit_mask[val_idx] = False
    val_acc = {lr: linear_probe(train_f[fit_mask], train_y[fit_mask], train_f[val_idx], train_y[val_idx],
                                num_classes, epochs, lr, 1024, device) for lr in LRS}
    best_lr = max(val_acc, key=val_acc.get)
    tuned = linear_probe(train_f, train_y, test_f, test_y, num_classes, epochs, best_lr, 1024, device)
    default_lr = cfg["eval"]["linear_lr"]
    default = linear_probe(train_f, train_y, test_f, test_y, num_classes, cfg["eval"]["linear_epochs"],
                           default_lr, 1024, device)
    result = {"experiment": cfg["experiment"], "method": cfg["method"]["name"], "dataset": cfg["data"]["dataset"],
              "seed": cfg["seed"], "lamb": cfg["method"].get("lamb"), "num_views": cfg["method"]["num_views"],
              "val_acc_by_lr": {str(k): v for k, v in val_acc.items()}, "best_lr": best_lr,
              "linear_top1_tuned": tuned, "linear_top1_default": default, "default_lr": default_lr,
              "probe_epochs": epochs}
    out = out_root / cfg["experiment"] / cfg["method"]["name"] / cfg["data"]["dataset"] / f"s{cfg['seed']}.json"
    write_json(out, result)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/probe_sweep"))
    p.add_argument("--data-root", default="./data")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()
    device = pick_device()
    for run_dir in args.run_dirs:
        if not (run_dir / "last.pt").exists():
            print(f"skip {run_dir}: no last.pt")
            continue
        r = sweep_run(run_dir, args.out, args.data_root, args.epochs, args.num_workers, device)
        print(f"{r['experiment']:22s} {r['method']:8s} {r['dataset']:9s} s{r['seed']}  "
              f"default {r['linear_top1_default']:.4f}  tuned {r['linear_top1_tuned']:.4f}  (lr {r['best_lr']})",
              flush=True)


if __name__ == "__main__":
    main()
