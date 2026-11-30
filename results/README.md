# Results

Copied from the Duke cluster (`/usr/xtmp/zy223/ece661-lejepa`). One JSON per finished run:
`<experiment>/<method>/<dataset>/s<seed>.json` (final metrics + full config).
`curves/` holds the per-epoch training logs (`metrics.jsonl`) for the same runs.
`summary.csv` is produced by `python scripts/collect_results.py results --out results/summary.csv`.

| Experiment folder | What |
|---|---|
| `exp2` | Matched comparison: 3 methods × CIFAR-10/100 × 3 seeds, 200 epochs |
| `exp3_lam*` | LeJEPA λ sweep on CIFAR-100 × 3 seeds (λ = 0.05 is in `exp2`) |
| `exp3_transfer_lam0.02` | Best CIFAR-100 λ re-run on CIFAR-10 × 3 seeds |
| `exp1_e800` | LeJEPA CIFAR-10, 800 epochs, seed 0 (reproduction check) |
| `simsiam_fix_e100` | SimSiam after paper-aligned fixes, 100 epochs (sanity check) |

The first Exp 3 attempt (`exp3_lambda`) was invalid (λ values shared a run directory) and
is not included.
