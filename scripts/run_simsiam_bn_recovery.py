"""Run the remaining eight CPU recalibrations with bounded concurrency.

The previously verified baseline lives in OUTPUT/baseline and is not repeated.
Each candidate's original checkpoint is preserved by recalibrate_simsiam_bn.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True,
                        help='Directory containing lr*/simsiam/cifar100/s0/last.pt')
    parser.add_argument('--train-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.jobs not in (1, 2):
        parser.error('Use one or two CPU jobs.')
    baseline = json.loads((args.output/'baseline/result.json').read_text())
    assert baseline['candidate'] == 'lr0.06_wd0.0005'
    candidates = [f'lr{lr}_wd{wd}' for lr in (0.03, 0.06, 0.12)
                  for wd in (0.00025, 0.0005, 0.001)
                  if (lr, wd) != (0.06, 0.0005)]
    sources = {c: args.checkpoints/c/'simsiam/cifar100/s0/last.pt' for c in candidates}
    assert all(p.is_file() for p in sources.values()), 'Retrieve all checkpoints first.'
    start = time.monotonic()

    def run(candidate):
        out = args.output/candidate
        out.mkdir(parents=True, exist_ok=True)
        if (out/'result.json').exists():
            raise FileExistsError(f'Preserving existing result: {out}')
        command = [sys.executable, '-u', str(Path(__file__).with_name('recalibrate_simsiam_bn.py')),
                   '--checkpoint', str(sources[candidate]), '--train-file', str(args.train_file),
                   '--output', str(out), '--threads', '4', '--batch-size', '256']
        print(json.dumps({'event': 'started', 'candidate': candidate,
                          'elapsed_seconds': time.monotonic()-start}), flush=True)
        with (out/'run.log').open('x') as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        record = {'candidate': candidate, 'returncode': process.returncode,
                  'elapsed_seconds': time.monotonic()-start}
        if process.returncode == 0:
            result = json.loads((out/'result.json').read_text())
            assert result['candidate'] == candidate
            assert result['validation_indices_sha256'] == baseline['validation_indices_sha256']
            assert result['probe_config'] == baseline['probe_config']
            assert result['learned_parameters_bitwise_unchanged'] and result['source_checkpoint_unmodified']
            record['linear_percent'] = 100*result['validation_linear_top1']
            record['knn_percent'] = 100*result['validation_knn_top1']
        print(json.dumps({'event': 'finished', **record}), flush=True)
        return record

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(run, candidates))
    summary = {'jobs': args.jobs, 'threads_per_job': 4, 'elapsed_seconds': time.monotonic()-start,
               'records': records, 'baseline_reused': True, 'new_tpu_reservations': 0}
    (args.output/'batch-execution.json').write_text(json.dumps(summary, indent=2)+'\n')
    if any(r['returncode'] for r in records):
        raise SystemExit('Some candidates failed; inspect their logs. No originals were overwritten.')
    print('All eight remaining candidates completed.', flush=True)


if __name__ == '__main__':
    main()
