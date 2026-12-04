# ECE661: LeJEPA as a Self-Supervised Backbone

Reproduce LeJEPA on CIFAR-10, compare it with SimCLR and SimSiam under matched conditions,
and sweep its SIGReg weight λ. Proposal: "Proposal v2" tab of the team Google Doc.

## Layout

```
configs/
  shared.yaml            # data, augmentations, backbone, epochs, eval: shared by ALL methods
  methods/{lejepa,simclr,simsiam}.yaml
  smoke.yaml             # tiny fake-data run for checks
sslbench/
  data.py                # CIFAR loaders, shared augmentations, class-balanced nested subsets
  backbones.py           # ResNet-18 with CIFAR stem (timm:<name> for the stretch goal)
  methods/
    base.py              # SSLMethod interface: forward(views) -> (loss, logs, feats), embed(x)
    lejepa.py            # LeJEPA loss; SIGReg from the official `lejepa` package
    sigreg.py            # SIGReg / Epps-Pulley written out; tested to match the official one
    simclr.py, simsiam.py
  eval.py                # k-NN, linear probes (1/10/100% labels), effective rank
train.py                 # pretrain + evaluate one run
scripts/collect_results.py
notebooks/colab_runner.ipynb
tests/
```

**What comes from upstream:** SIGReg (Epps-Pulley test + random slicing) is imported from
the official repo, [rbalestr-lab/lejepa](https://github.com/rbalestr-lab/lejepa), pinned to
commit `c293d29` in `pyproject.toml`. That repo ships the loss library only. The training
loop follows its `MINIMAL.md` (projector MLP, `(1-λ)·pred + λ·SIGReg`, online probe) adapted
to ResNet-18 + CIFAR, using the paper's Algorithm 2 rule for ResNets: every view is a global
view. Upstream license is CC BY-NC 4.0 (fine for coursework).

## Setup

```bash
pip install -e ".[dev]"
python -m pytest -q          # ~2 min on CPU; includes 1-epoch runs of all 3 methods on fake data
```

## Running

```bash
python train.py --method lejepa                                   # defaults: CIFAR-10, seed 0
python train.py --method simclr --seed 1 --set data.dataset=cifar100 --set experiment=exp2
python train.py --method lejepa --set method.lamb=0.2 --set experiment=exp3_lambda
python scripts/collect_results.py results/
```

## Running on the ECE 661 TPU

The trainer supports both native TorchTPU (`--device tpu`) and PyTorch/XLA (`--device
xla`). For the course's Ubuntu Resolute image, use native TorchTPU with the image's
Python 3.14 environment; the older XLA path requires a compatible Python/XLA runtime.
Install TorchTPU in a fresh environment on the remote TPU VM, following the current
[PyTorch TPU installation guide](https://docs.pytorch.org/get-started/additional-platforms/):

```bash
python3 -m venv ~/venvs/ece661-tpu
source ~/venvs/ece661-tpu/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch_tpu
python -m pip install -e .
python -m pip check
```

Check that PyTorch sees the TPU before training:

```bash
python -c 'import torch; print(torch.accelerator.is_available(), torch.accelerator.device_count(), torch.accelerator.current_accelerator())'
```

Also check that `/mnt/group` is mounted before using it for checkpoints; the VM's local
disk is temporary.

For a course-provided PyTorch/XLA environment instead, verify XLA discovery:

```bash
PJRT_DEVICE=TPU python -c 'import torch_xla.core.xla_model as xm; print(xm.get_xla_supported_devices("TPU"))'
```

Select the backend matching the installed runtime. For TorchTPU, replace the path
components with your own unique directory under `/mnt/group`:

```bash
python train.py --device tpu --method lejepa --seed 0 \
  --set experiment=exp1_repro \
  --runs-dir /mnt/group/NETID/ECE661-LeJEPA/runs \
  --results-dir /mnt/group/NETID/ECE661-LeJEPA/results
```

Both explicit TPU options fail early if their runtime or a device is unavailable, rather
than silently continuing on CPU. Use `--resume` to continue from a checkpoint at the same
run path. LeJEPA selects this repository's local SIGReg implementation on TPU, which is
intended to match the official implementation without backend-specific assumptions. The
run writes checkpoints and results to the paths above; keep them on mounted group storage
and verify a checkpoint can be restored before relying on it. This is a single-device path;
the trainer does not launch distributed work across multiple TPU chips.

Every run writes config, per-epoch `metrics.jsonl`, and `last.pt` under
`runs/<experiment>/<method>/<dataset>/[lambda_<value>/]s<seed>/`, plus final metrics under
`results/<experiment>/<method>/<dataset>/[lambda_<value>/]s<seed>.json`. The lambda directory
is included for LeJEPA runs so different sweep values keep separate checkpoints and logs.
`--resume` continues from that run's `last.pt` after a Colab disconnect.

## Colab through VS Code

The Colab VS Code extension runs the notebook kernel on a Colab VM; your local checkout is
not on that VM. So:

1. Edit code locally, commit, `git push` your branch.
2. Open `notebooks/colab_runner.ipynb` in VS Code, select a Colab GPU kernel.
3. Set `REPO_URL` / `BRANCH`, run the **Get the code** cell (clones, or pulls on re-run).
4. Run. Keep `--runs-dir` / `--results-dir` on Google Drive so they survive disconnects.

## Team workflow

| Person | Owns | Deliverable |
|---|---|---|
| A: infra & eval | `data.py`, `eval.py`, `train.py`, `configs/shared.yaml`, analysis | Shared pipeline, cost probe, figures, poster lead |
| B: LeJEPA | `methods/lejepa.py`, `methods/sigreg.py`, `configs/methods/lejepa.yaml` | Exp 1 reproduction, Exp 3 λ sweep |
| C: baselines | `methods/simclr.py`, `methods/simsiam.py`, their configs | Exp 2 matched comparison |

Fill in `.github/CODEOWNERS` with your GitHub usernames.

**Gates:** G1 skeleton (this commit) → G2 all methods pass a short CIFAR run and cost per run
is measured, then epochs are locked → G3 all runs done → G4 poster (Dec 9).

**Rules**
- `main` is protected: PRs only, one approval from a teammate, tests green.
- Branch names: `infra/<topic>`, `lejepa/<topic>`, `baselines/<topic>`, `exp/<name>`.
  Rebase on `main` before opening a PR; keep PRs small and merge every 1–2 days.
- After G2, changing `configs/shared.yaml` needs all three approvals.
- Commit configs and result JSONs, never checkpoints or data. Tag the commit used for final
  runs (`git tag exp2-final`).

## Branches

- `main`: working implementation, use this for experiments.
- `to-be-implemented`: same repo with the core algorithms removed, plus `DIRECTIONS.md`, for
  learning to implement them yourself. The tests are the grader.
