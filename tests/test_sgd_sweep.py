import argparse
import copy
import json

import numpy as np
import pytest
import torch
import yaml

import train
from scripts import sgd_sweep as sweep


def spec():
    return yaml.safe_load((sweep.ROOT / 'configs/sweeps/simsiam_sgd_tpu.yaml').read_text())


def test_grid_preserves_simsiam_architecture_and_includes_baseline():
    rows = sweep.candidates(spec())
    assert len(rows) == 9
    assert len({r['id'] for r in rows}) == 9
    first = rows[0]['config']
    assert first['method']['name'] == 'simsiam'
    assert first['method']['proj_dim'] == 2048
    assert first['method']['pred_hidden'] == 512
    assert first['optim']['lr'] == 0.06
    assert first['optim']['weight_decay'] == 0.0005
    assert all(r['config']['train']['epochs'] == 200 for r in rows)


def test_validation_is_disjoint_balanced_and_repeatable():
    labels = np.repeat(np.arange(100), 500)
    fit, val = sweep.split_indices(labels, 0.1, 661)
    assert (len(fit), len(val)) == (45000, 5000)
    assert not set(fit) & set(val)
    assert len(set(fit) | set(val)) == 50000
    assert np.all(np.bincount(labels[val]) == 50)
    assert np.array_equal(sweep.split_indices(labels, 0.1, 661)[1], val)


def test_validation_does_not_construct_test_dataset(monkeypatch):
    import sslbench.data as data
    import sslbench.eval as evaluation
    calls = []
    def dataset(name, root, train):
        calls.append(train)
        assert train is True
        return data.FakeImages(size=20)
    monkeypatch.setattr(data, 'base_dataset', dataset)
    monkeypatch.setattr(evaluation, 'extract_features', lambda *a, **k: ('features', 'labels'))
    cfg = {'data': {'dataset': 'fake', 'root': '/unused', 'num_workers': 0}}
    assert sweep.validation_features(None, cfg, 'cpu') == ('features', 'labels')
    assert calls == [True]


def test_manifest_rejects_changed_experiment(tmp_path):
    args = argparse.Namespace(output=str(tmp_path), data_root='/example/data')
    sweep.prepare(args, sweep.candidates(spec()), spec())
    altered = copy.deepcopy(spec())
    altered['settings'][0]['lr'] = 3.0
    with pytest.raises(ValueError, match='different sweep'):
        sweep.prepare(args, sweep.candidates(altered), altered)


def test_partial_results_do_not_declare_winner(tmp_path):
    args = argparse.Namespace(output=str(tmp_path), data_root='/example/data')
    rows = sweep.candidates(spec())
    sweep.prepare(args, rows, spec())
    sweep.atomic_json(tmp_path / 'validation' / 'one.json', {
        'candidate': rows[0]['id'], 'config_sha256': sweep.digest(rows[0]['config']),
        'validation_linear_top1': 0.6})
    result = sweep.report(tmp_path)
    assert result['completed'] == 1 and not result['complete']
    assert 'selected_candidate' not in result
    assert result['ranking'][0]['gain_vs_baseline_percentage_points'] == 0


def test_ranked_gain_uses_same_sweep_baseline(tmp_path):
    args = argparse.Namespace(output=str(tmp_path), data_root='/example/data')
    rows = sweep.candidates(spec())
    sweep.prepare(args, rows, spec())
    for row, accuracy in zip(rows[:2], [0.6, 0.615]):
        sweep.atomic_json(tmp_path / 'validation' / (row['id'] + '.json'), {
            'candidate': row['id'], 'config_sha256': sweep.digest(row['config']),
            'validation_linear_top1': accuracy})
    result = sweep.report(tmp_path)
    assert result['ranking'][0]['candidate'] == rows[1]['id']
    assert result['ranking'][0]['gain_vs_baseline_percentage_points'] == pytest.approx(1.5)
    assert result['ranking'][0]['lr'] == 0.06
    assert result['ranking'][0]['weight_decay'] == 0.00025


def test_two_hosts_cover_grid_once_and_merge_correctly(tmp_path):
    rows = sweep.candidates(spec())
    parts = [sweep.shard_rows(rows, i, 2) for i in range(2)]
    ids = [r['id'] for part in parts for r in part]
    assert len(ids) == len(set(ids)) == 9
    assert set(ids) == {r['id'] for r in rows}
    for i in range(2):
        output = tmp_path / str(i)
        local_rows = sweep.candidates(spec())
        sweep.prepare(argparse.Namespace(output=str(output), data_root='/same/data'), local_rows, spec())
        for row in sweep.shard_rows(local_rows, i, 2):
            sweep.atomic_json(output / 'validation' / (row['id'] + '.json'), {
                'candidate': row['id'], 'config_sha256': sweep.digest(row['config']),
                'validation_linear_top1': 0.6})
    assert not sweep.report(tmp_path / '0')['complete']
    combined = sweep.report(tmp_path / '0', [tmp_path / '1'])
    assert combined['complete'] and combined['completed'] == 9


class TinyMethod(torch.nn.Module):
    feat_dim = 4
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3, 4)
        self.dropout = torch.nn.Dropout(0.2)
    def forward(self, views):
        feats = self.dropout(self.layer(views[:, 0].mean((-2, -1))))
        loss = feats.square().mean()
        return loss, {'loss': loss.detach()}, feats.detach()


def test_pilot_resumes_schedule_and_rng_without_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(train, 'build_method', lambda cfg: TinyMethod())
    monkeypatch.setattr(train, 'pretrain_loader', lambda cfg: [
        (torch.ones(8, 2, 3, 4, 4), torch.arange(8) % 10) for _ in range(2)])
    common = ['--method', 'simsiam', '--device', 'cpu', '--skip-eval',
              '--set', 'data.dataset=fake', '--set', 'train.epochs=3',
              '--set', 'train.warmup_epochs=1', '--set', 'train.save_every=1']
    resumed = common + ['--runs-dir', str(tmp_path / 'paused')]
    train.main(resumed + ['--stop-after-epochs', '1'])
    checkpoint = tmp_path / 'paused/dev/simsiam/fake/s0/last.pt'
    first = torch.load(checkpoint, weights_only=True)
    assert first['epoch'] == 0 and first['config']['train']['epochs'] == 3
    before = checkpoint.read_bytes()
    with pytest.raises(ValueError, match='Checkpoint exists'):
        train.main(resumed)
    assert checkpoint.read_bytes() == before
    with pytest.raises(ValueError, match='different configuration'):
        train.main(resumed + ['--resume', '--set', 'optim.lr=0.2'])
    train.main(resumed + ['--resume'])
    final = torch.load(checkpoint, weights_only=True)
    assert final['epoch'] == 2 and final['step'] == 6
    train.main(common + ['--runs-dir', str(tmp_path / 'continuous')])
    continuous = torch.load(tmp_path / 'continuous/dev/simsiam/fake/s0/last.pt', weights_only=True)
    for key in final['model']:
        torch.testing.assert_close(final['model'][key], continuous['model'][key], rtol=0, atol=0)
    assert not checkpoint.with_suffix('.tmp').exists()
