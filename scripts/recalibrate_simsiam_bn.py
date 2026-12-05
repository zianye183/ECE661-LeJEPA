"""Recover frozen-backbone evaluation statistics without updating learned weights.

CPU-only, one forward pass over the 45k fit partition, then the original 45k/5k
validation probe. Uses no official test images and never overwrites the source
checkpoint. The repaired model is for frozen-backbone evaluation only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.optim.swa_utils import update_bn
from torchvision.datasets import CIFAR100

from scripts.sgd_sweep import split_indices
from sslbench.data import STATS
from sslbench.eval import effective_rank, knn_accuracy, linear_probe
from sslbench.methods import build_method


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--train-file', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=256)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'result.json').exists() or (args.output/'backbone_bn_recalibrated.pt').exists():
        raise ValueError('Use a fresh output folder; source and prior artifacts are preserved.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    source_hash = sha256(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = checkpoint['config']
    assert cfg['method']['name'] == 'simsiam' and cfg['data']['dataset'] == 'cifar100'
    assert checkpoint['epoch'] == 199 and checkpoint['step'] == 39000
    # Verify the official CIFAR training file before deserializing its pickle.
    assert hashlib.md5(args.train_file.read_bytes()).hexdigest() == CIFAR100.train_list[0][1]
    with args.train_file.open('rb') as stream:
        raw = pickle.load(stream, encoding='latin1')
    images = torch.from_numpy(raw['data'].reshape(-1, 3, 32, 32).copy())
    labels = torch.tensor(raw['fine_labels'], dtype=torch.long)
    fit, val = split_indices(labels.numpy(), .1, 661)
    assert len(fit) == 45000 and len(val) == 5000 and not np.intersect1d(fit, val).size
    mean, std = [torch.tensor(v)[None, :, None, None] for v in STATS['cifar100']]
    model = build_method(cfg).cpu().float().eval()
    model.load_state_dict(checkpoint['model'])
    bn = [m for m in model.backbone.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert len(bn) == 20
    defaults = sum(bool((m.running_mean == 0).all() and (m.running_var == 1).all()) for m in bn)
    start = time.monotonic()

    def normalized(indices, phase):
        for offset in range(0, len(indices), args.batch_size):
            idx = indices[offset:offset+args.batch_size]
            x = images[idx].float().mul_(1/255).sub_(mean).div_(std)
            yield x
            if offset == 0 or (offset//args.batch_size+1) % 25 == 0 or offset+len(idx) == len(indices):
                status = {'phase': phase, 'images_done': offset+len(idx), 'images_total': len(indices),
                          'elapsed_seconds': round(time.monotonic()-start, 1)}
                atomic_json(args.output/'progress.json', status)
                print(json.dumps(status), flush=True)

    # No labels, optimizer, gradients, or held-out examples enter recalibration.
    # update_bn resets only the backbone BN buffers and averages batch statistics.
    update_bn(normalized(fit, 'recalibrating'), model.backbone, device='cpu')
    model.eval()
    calibration_seconds = time.monotonic()-start
    after = model.state_dict()
    changed = [k for k, v in after.items() if not torch.equal(v, checkpoint['model'][k])]
    allowed = {k for k in after if k.startswith('backbone.') and
               k.endswith(('.running_mean', '.running_var', '.num_batches_tracked'))}
    assert set(changed) <= allowed and len(changed) == 60, changed
    assert all(torch.equal(v, checkpoint['model'][k]) for k, v in model.named_parameters())
    assert all(m.running_var.min() > 0 and torch.isfinite(m.running_var).all() for m in bn)
    metadata = {'candidate': cfg['experiment'].split('/')[-1], 'source_checkpoint_sha256': source_hash,
                'repair': 'torch.optim.swa_utils.update_bn on backbone only',
                'calibration_examples': len(fit), 'calibration_data': 'fit partition only; deterministic unaugmented CIFAR evaluation normalization',
                'calibration_labels_used': False, 'calibration_validation_images_used': False,
                'calibration_batch_size': args.batch_size, 'device': 'cpu', 'torch': str(torch.__version__),
                'split_seed': 661, 'validation_indices_sha256': hashlib.sha256(val.astype('<i8').tobytes()).hexdigest(),
                'original_epoch': checkpoint['epoch'], 'original_step': checkpoint['step'],
                'learned_parameters_bitwise_unchanged': True, 'changed_state_keys': changed,
                'default_backbone_bn_layers_before': defaults, 'backbone_bn_layers': len(bn),
                'calibration_seconds': calibration_seconds, 'test_set_accessed': False,
                'intended_use': 'frozen-backbone evaluation only; projector BN statistics are not repaired'}
    atomic_json(args.output/'calibration.json', metadata)
    torch.save({'model': after, 'config': cfg, 'calibration': metadata}, args.output/'backbone_bn_recalibrated.pt')
    restored = torch.load(args.output/'backbone_bn_recalibrated.pt', map_location='cpu', weights_only=True)
    assert all(torch.equal(v, restored['model'][k]) for k, v in after.items())
    model.load_state_dict(restored['model'])
    metadata['repaired_checkpoint_state_reload_verified'] = True
    buffers_before_eval = {k: v.clone() for k, v in model.named_buffers()}
    with torch.no_grad():
        feats = torch.cat([model.embed(x) for x in normalized(np.arange(len(images)), 'extracting_frozen_features')])
    assert bool(torch.isfinite(feats).all())
    assert all(torch.equal(v, buffers_before_eval[k]) for k, v in model.named_buffers())
    extraction_seconds = time.monotonic()-start-calibration_seconds
    torch.save({'features': feats, 'labels': labels, 'fit': torch.from_numpy(fit), 'val': torch.from_numpy(val)},
               args.output/'frozen_features.pt')
    ev = cfg['eval']
    print('Fitting the unchanged 100-epoch linear probe on 45k frozen features.', flush=True)
    score = linear_probe(feats[fit], labels[fit], feats[val], labels[val], 100,
                         epochs=ev['linear_epochs'], lr=ev['linear_lr'], batch_size=ev['linear_batch_size'],
                         device='cpu', seed=0)
    result = {**metadata, 'fit_examples': len(fit), 'validation_examples': len(val),
              'validation_linear_top1': score,
              'validation_knn_top1': knn_accuracy(feats[fit], labels[fit], feats[val], labels[val], 100,
                                                 ev['knn_k'], ev['knn_temperature']),
              'validation_effective_rank': effective_rank(feats[val]),
              'feature_extraction_seconds': extraction_seconds,
              'eval_bn_buffers_unchanged': True, 'probe_config': ev,
              'source_checkpoint_unmodified': sha256(args.checkpoint) == source_hash,
              'elapsed_seconds': time.monotonic()-start}
    assert result['source_checkpoint_unmodified']
    atomic_json(args.output/'result.json', result)
    atomic_json(args.output/'progress.json', {'phase': 'complete', 'elapsed_seconds': result['elapsed_seconds']})
    print(json.dumps({k:v for k,v in result.items() if k not in {'changed_state_keys','probe_config'}}, indent=2), flush=True)


if __name__ == '__main__':
    main()
