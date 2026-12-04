"""Run independent SGD candidates per TPU chip, selecting on train-only validation.

The coordinator deliberately never imports torch or initializes a TPU backend.
Outputs and data must be on persistent storage. Use `plan` before `run`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else copy.deepcopy(v)
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def shard_rows(rows, index, count):
    if count < 1 or not 0 <= index < count:
        raise ValueError('shard-index must be in [0, shards)')
    return rows[index::count]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def candidates(spec):
    base = merge(yaml.safe_load((ROOT / 'configs/shared.yaml').read_text()),
                 yaml.safe_load((ROOT / 'configs/methods' / (spec['method'] + '.yaml')).read_text()))
    base = merge(base, spec['fixed'])
    base['data']['dataset'] = spec['dataset']
    base['seed'] = spec['seed']
    rows = []
    settings = spec['settings']
    for setting in settings:
        lr, wd = setting['lr'], setting['weight_decay']
        cfg = copy.deepcopy(base)
        cfg['optim'].update(name='sgd', lr=lr, weight_decay=wd)
        key = f'lr{lr:g}_wd{wd:g}'
        cfg['experiment'] = f"{spec['name']}/{key}"
        rows.append({'id': key, 'config': cfg})
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate candidates in sweep')
    return rows


def split_indices(labels, fraction, seed):
    import numpy as np
    from sslbench.data import class_balanced_indices
    if not 0 < fraction < 1:
        raise ValueError('Validation fraction must be between zero and one')
    val = class_balanced_indices(labels, fraction, seed)
    fit = np.setdiff1d(np.arange(len(labels)), val)
    if not len(fit) or set(np.unique(labels[fit])) != set(np.unique(labels[val])):
        raise ValueError('Both partitions must contain every class')
    return fit, val


def validation_features(model, cfg, device):
    from sslbench.data import base_dataset, Transformed, eval_transform
    from sslbench.eval import extract_features
    # Deliberately never constructs the official test dataset.
    ds = Transformed(base_dataset(cfg['data']['dataset'], cfg['data']['root'], train=True),
                     eval_transform(cfg['data']['dataset']))
    return extract_features(model, ds, device, num_workers=cfg['data']['num_workers'])


def validate(args):
    import importlib.metadata
    import platform
    import torch
    from sslbench.data import NUM_CLASSES
    from sslbench.eval import linear_probe, knn_accuracy, effective_rank
    from sslbench.methods import build_method
    from sslbench.utils import pick_device
    cfg = yaml.safe_load(Path(args.config).read_text())
    spec = yaml.safe_load(Path(args.spec).read_text())
    device = pick_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint['config'] != cfg or checkpoint['epoch'] + 1 != cfg['train']['epochs']:
        raise ValueError('Only complete checkpoints with matching configs can be ranked')
    model = build_method(cfg).to(device)
    model.load_state_dict(checkpoint['model'])
    features, labels = validation_features(model, cfg, device)
    fit, val = split_indices(labels.numpy(), spec['validation_fraction'], spec['validation_seed'])
    n = NUM_CLASSES[cfg['data']['dataset']]
    ev = cfg['eval']
    # Identical CPU probes avoid small irregular TPU operations during ranking.
    score = linear_probe(features[fit], labels[fit], features[val], labels[val], n,
                         epochs=ev['linear_epochs'], lr=ev['linear_lr'],
                         batch_size=ev['linear_batch_size'], device='cpu', seed=0)
    result = {'candidate': args.candidate, 'validation_linear_top1': score,
              'validation_knn_top1': knn_accuracy(features[fit], labels[fit], features[val], labels[val],
                                                  n, ev['knn_k'], ev['knn_temperature']),
              'validation_effective_rank': effective_rank(features[val]),
              'fit_examples': len(fit), 'validation_examples': len(val),
              'validation_indices_sha256': hashlib.sha256(val.astype('<i8').tobytes()).hexdigest(),
              'selection_metric': 'validation_linear_top1', 'test_set_accessed': False,
              'ssl_uses_all_train_images': True, 'validation_seed': spec['validation_seed'],
              'config': cfg, 'config_sha256': digest(cfg), 'device': str(device),
              'probe_device': 'cpu', 'python': platform.python_version(), 'torch': str(torch.__version__),
              'train_time_s': checkpoint.get('train_time_s'),
              'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    try:
        result['torch_tpu'] = importlib.metadata.version('torch_tpu')
    except importlib.metadata.PackageNotFoundError:
        result['torch_tpu'] = None
    atomic_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'config'}), flush=True)


def prepare(args, rows, spec):
    out = Path(args.output).resolve()
    for row in rows:
        row['config']['data']['root'] = str(Path(args.data_root).resolve())
    manifest = {'spec': spec, 'candidates': rows, 'base_branch': 'infra/tpu-support',
                'base_commit': 'e488451077bc20e86f7c3db9f8fb4fdcf057da4e'}
    path = out / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Output directory belongs to a different sweep. Use a new directory.')
    atomic_json(path, manifest)
    for row in rows:
        folder = out / 'configs'
        folder.mkdir(exist_ok=True)
        (folder / (row['id'] + '.yaml')).write_text(yaml.safe_dump(row['config'], sort_keys=False))
    return out


def worker(args, rows, out, index, count, chip):
    selected = rows[index::count]
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    if chip is not None:
        env['TPU_VISIBLE_DEVICES'] = chip
    completed = 0
    for row in selected:
        result = out / 'validation' / (row['id'] + '.json')
        if result.exists():
            saved = json.loads(result.read_text())
            if saved['config_sha256'] != digest(row['config']):
                raise ValueError('Existing result has a different config')
            continue
        if args.max_runs is not None and completed >= args.max_runs:
            break
        cfgpath = out / 'configs' / (row['id'] + '.yaml')
        cfg = row['config']
        run = out / 'runs' / cfg['experiment'] / cfg['method']['name'] / cfg['data']['dataset'] / f"s{cfg['seed']}"
        checkpoint = run / 'last.pt'
        command = [sys.executable, '-u', str(ROOT / 'train.py'), '--method', cfg['method']['name'],
                   '--config', str(cfgpath), '--device', args.device, '--runs-dir', str(out / 'runs'),
                   '--results-dir', str(out / 'unused_test_results'), '--skip-eval']
        if checkpoint.exists():
            command.append('--resume')
        if args.stop_after_epochs:
            command += ['--stop-after-epochs', str(args.stop_after_epochs)]
        logdir = out / 'logs'
        logdir.mkdir(exist_ok=True)
        statuspath = out / f'worker_{index}_status.json'
        try:
            atomic_json(statuspath, {'candidate': row['id'], 'state': 'training', 'pid': os.getpid(),
                                     'visible_tpu_devices': chip, 'started_unix': time.time()})
            with (logdir / (row['id'] + '.log')).open('a', buffering=1) as log:
                log.write('COMMAND ' + json.dumps(command) + '\n')
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                progress = json.loads((run / 'progress.json').read_text())
                if progress['completed_epochs'] < cfg['train']['epochs']:
                    atomic_json(statuspath, {'candidate': row['id'], 'state': 'pilot_paused', **progress})
                    return
                atomic_json(statuspath, {'candidate': row['id'], 'state': 'validating'})
                command = [sys.executable, '-u', str(Path(__file__).resolve()), 'validate',
                           '--spec', str(Path(args.spec).resolve()), '--config', str(cfgpath),
                           '--checkpoint', str(checkpoint), '--candidate', row['id'],
                           '--device', args.device, '--output', str(result)]
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            completed += 1
            print(f"Finished {row['id']}: {json.loads(result.read_text())['validation_linear_top1']:.4f}", flush=True)
        except Exception as exc:
            atomic_json(statuspath, {'candidate': row['id'], 'state': 'failed', 'error': str(exc)})
            raise
    atomic_json(out / f'worker_{index}_status.json', {'state': 'finished', 'new_completed': completed})


def report(out, merge_from=()):
    path = Path(out)
    manifest = json.loads((path / 'manifest.json').read_text())
    sources = [path, *(Path(p) for p in merge_from)]
    rows = []
    for source in sources:
        if json.loads((source / 'manifest.json').read_text()) != manifest:
            raise ValueError('Cannot combine results from different sweep manifests')
        rows.extend(json.loads(p.read_text()) for p in (source / 'validation').glob('*.json'))
    expected = {r['id']: r for r in manifest['candidates']}
    if len({r['candidate'] for r in rows}) != len(rows):
        raise ValueError('Duplicate candidate results cannot be ranked')
    for r in rows:
        if r['candidate'] not in expected or r['config_sha256'] != digest(expected[r['candidate']]['config']):
            raise ValueError('Result does not match manifest')
    rows.sort(key=lambda r: (-r['validation_linear_top1'], r['candidate']))
    baseline_id = manifest['candidates'][0]['id']
    baseline = next((r['validation_linear_top1'] for r in rows if r['candidate'] == baseline_id), None)
    summary = {'planned': len(expected), 'completed': len(rows),
               'complete': len(rows) == len(expected),
               'result_sources': [str(p) for p in sources],
               'baseline_candidate': baseline_id, 'baseline_validation_linear_top1': baseline,
               'ranking': [{'candidate': r['candidate'],
                            'lr': expected[r['candidate']]['config']['optim']['lr'],
                            'weight_decay': expected[r['candidate']]['config']['optim']['weight_decay'],
                            'validation_linear_top1': r['validation_linear_top1'],
                            'gain_vs_baseline_percentage_points':
                                None if baseline is None else 100 * (r['validation_linear_top1'] - baseline),
                            'validation_effective_rank': r.get('validation_effective_rank'),
                            'train_time_s': r.get('train_time_s')}
                           for r in rows]}
    if summary['complete']:
        summary['selected_candidate'] = rows[0]['candidate']
    atomic_json(path / 'ranking.json', summary)
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'run', 'validate', 'report'])
    p.add_argument('--spec', default=str(ROOT / 'configs/sweeps/simsiam_sgd_tpu.yaml'))
    p.add_argument('--output', default='runs/simsiam_sgd_tpu_sweep')
    p.add_argument('--data-root', default='data')
    p.add_argument('--device', default='tpu', choices=['cpu', 'cuda', 'mps', 'tpu', 'xla'])
    p.add_argument('--chips', help='independent TPU device IDs, e.g. 0,1,2,3')
    p.add_argument('--shard-index', type=int, default=0, help='host index for separate one-chip machines')
    p.add_argument('--shards', type=int, default=1, help='number of hosts; each must use a separate output directory')
    p.add_argument('--merge-from', action='append', default=[], help='additional host output directory for report')
    p.add_argument('--max-runs', type=int, help='maximum new runs per chip in this invocation')
    p.add_argument('--stop-after-epochs', type=int, help='pause each chip after a pilot, keeping the full schedule')
    p.add_argument('--config')
    p.add_argument('--checkpoint')
    p.add_argument('--candidate')
    args = p.parse_args(argv)
    if args.action == 'validate':
        return validate(args)
    if args.action == 'report':
        return report(args.output, args.merge_from)
    spec = yaml.safe_load(Path(args.spec).read_text())
    rows = candidates(spec)
    if args.action == 'plan':
        print(json.dumps({'count': len(rows), 'candidates': rows}, indent=2))
        return
    chips = args.chips.split(',') if args.chips else [None]
    if args.chips and (args.device != 'tpu' or len(set(chips)) != len(chips) or not all(c.isdigit() for c in chips)):
        p.error('chips must be unique integer native TPU device IDs')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # One coordinator owns this sweep directory, even across separate SSH sessions.
    with (out / 'sweep.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args, rows, spec)
        selected = shard_rows(rows, args.shard_index, args.shards)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chips)) as pool:
            jobs = [pool.submit(worker, args, selected, out, i, len(chips), chip) for i, chip in enumerate(chips)]
            for job in concurrent.futures.as_completed(jobs):
                job.result()
        report(out)


if __name__ == '__main__':
    main()
