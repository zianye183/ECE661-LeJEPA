#!/bin/bash
# Tuned linear-probe re-evaluation of finished runs (one GPU, runs sequentially).
# Usage: sbatch --output=$ROOT/logs/probe_sweep_%j.out scripts/slurm/probe_sweep.sbatch
#SBATCH --job-name=probe_sweep
#SBATCH --partition=compsci-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
ROOT=${ECE661_ROOT:-/usr/xtmp/$USER/ece661-lejepa}
source "$ROOT/venv/bin/activate"
cd "$ROOT/repo"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) commit=$(git rev-parse --short HEAD)"
python scripts/probe_sweep.py "$ROOT"/runs/exp2/*/*/s* "$ROOT"/runs/exp1_e800/*/*/s* \
  --out "$ROOT/results/probe_sweep" --data-root "$ROOT/data" --num-workers 5
