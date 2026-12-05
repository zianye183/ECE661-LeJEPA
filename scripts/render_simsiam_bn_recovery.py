"""Publish a separate table for the nine training-only BN-recalibrated evaluations."""
from __future__ import annotations

import argparse
import html
import itertools
import json
from pathlib import Path

from render_simsiam_tpu_table import Canvas, BLUE, INK, MUTED, shade


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True, help='Original sweep result directory')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((args.results/'recalibrated/validation').glob('*.json')):
        r = json.loads(path.read_text())
        raw = json.loads((args.results/'validation'/path.name).read_text())
        assert r['candidate'] == raw['candidate']
        assert r['validation_indices_sha256'] == raw['validation_indices_sha256']
        assert r['probe_config'] == raw['config']['eval']
        assert r['learned_parameters_bitwise_unchanged'] and r['source_checkpoint_unmodified']
        assert not r['test_set_accessed'] and not r['calibration_validation_images_used']
        assert r['fit_examples'] == 45000 and r['validation_examples'] == 5000
        o = raw['config']['optim']
        rows.append(dict(candidate=r['candidate'], lr=o['lr'], wd=o['weight_decay'],
                         product=round(o['lr']*o['weight_decay'], 10),
                         knn=100*r['validation_knn_top1'], linear=100*r['validation_linear_top1'],
                         rank=r['validation_effective_rank'], raw_linear=100*raw['validation_linear_top1'],
                         calibration_seconds=r['calibration_seconds'], evaluation_seconds=r['elapsed_seconds']))
    assert len(rows) == 9 and len({r['candidate'] for r in rows}) == 9
    rows.sort(key=lambda r: (r['product'], r['lr']))
    baseline = next(r for r in rows if r['candidate'] == 'lr0.06_wd0.0005')
    best = max(rows, key=lambda r: r['linear'])
    best_group = [r for r in rows if r['product'] == best['product']]
    other_groups = [r for r in rows if r['product'] != best['product']]
    metrics = ['knn', 'linear', 'rank']
    bounds = {k: (min(r[k] for r in rows), max(r[k] for r in rows)) for k in metrics}
    c = Canvas('SimSiam SGD: nine recalibrated validation results, with original learned weights')
    c.text(45, 38, 'SimSiam SGD: recalibrated sweep', 52, bold=True)
    c.text(45, 116, 'CIFAR-100  ·  Seed 0  ·  200 epochs  ·  10-epoch warmup  ·  Batch size 256', 27, MUTED)
    c.rect(45, 166, 1610, 74, '#E8F4F2', 9)
    c.text(62, 178, 'TRAINING-ONLY BATCHNORM RECALIBRATION', 23, '#216356', bold=True)
    c.text(62, 211, 'All 9 checkpoints evaluated · Learned weights unchanged · Original checkpoints preserved', 22, '#216356')
    xs = [45, 290, 450, 740, 1040, 1385]
    widths = [225, 140, 270, 280, 325, 270]
    heads = [('Peak LR × WD', 'grouped'), ('Peak LR', ''), ('Weight decay', ''),
             ('Validation k-NN', 'top-1 accuracy'), ('Frozen linear probe', 'validation top-1 accuracy'),
             ('Effective rank', 'validation features')]
    for x, (top, bottom) in zip(xs, heads):
        c.text(x+7, 269, top, 23, bold=True)
        if bottom:
            c.text(x+7, 303, bottom, 19, MUTED)
    c.rect(45, 333, 1610, 2, '#DCE5ED')
    y = 347
    table = []
    for product, grouped in itertools.groupby(rows, key=lambda r: r['product']):
        group = list(grouped)
        gh = len(group)*64+(len(group)-1)*8
        c.rect(45, y, 225, gh, '#EFF4F8', 9)
        c.text(62, y+gh/2-23, f'{product:.7f}'.rstrip('0'), 25, bold=True, mono=True)
        c.text(62, y+gh/2+13, f'{len(group)} setting'+('s' if len(group)>1 else ''), 19, MUTED)
        for r in group:
            c.text(xs[1]+7, y+19, f'{r["lr"]:.2f}', 27, mono=True)
            is_baseline = r['candidate'] == baseline['candidate']
            c.text(xs[2]+7, y+12 if is_baseline else y+19, f'{r["wd"]:g}', 27, mono=True)
            if is_baseline:
                c.text(xs[2]+7, y+44, 'branch baseline', 16, MUTED)
            for j, key in enumerate(metrics, start=3):
                low, high = bounds[key]
                c.rect(xs[j], y, widths[j], 64, shade(r[key], low, high), 9)
                win = abs(r[key]-high) < 1e-9
                if win:
                    c.star(xs[j]+22, y+32)
                value = f'{r[key]:.2f}'+('%' if key != 'rank' else '')
                c.text(xs[j]+widths[j]-16, y+19, value, 27, BLUE if win else INK,
                       mono=True, bold=win, align='right')
            cells = [f'{r["product"]:.7f}'.rstrip('0'), f'{r["lr"]:.2f}', f'{r["wd"]:g}',
                     f'{r["knn"]:.2f}%', f'{r["linear"]:.2f}%', f'{r["rank"]:.2f}', f'{r["raw_linear"]:.2f}%']
            table.append('<tr>'+''.join(f'<td>{html.escape(v)}</td>' for v in cells)+'</tr>')
            y += 72
        y += 10
    c.rect(45, 1050, 1610, 2, '#DCE5ED')
    c.text(45, 1072, '45,000 fit / 5,000 held-out train images · Calibration uses fit images only · No official test-set scores', 21, MUTED)
    c.text(45, 1106, 'Fixed 100-epoch linear probe · One seed · Post-training recalibration, not an error-free-training replication', 21, MUTED)
    c.star(54, 1150, 9)
    c.text(74, 1140, 'Highest value within each column · Blue shading is relative within this sweep · 9/9 evaluated', 21, MUTED)
    c.save(args.output/'simsiam_bn_recalibrated_sweep')
    payload = {'status': 'all_nine_recalibrated', 'metric_scope': '45k fit / 5k held-out training validation',
               'selection_metric': 'validation_linear_top1', 'selected_candidate': best['candidate'],
               'single_seed': True, 'test_set_accessed': False, 'rows': rows}
    (args.output/'table-data.json').write_text(json.dumps(payload, indent=2)+'\n')
    delta = best['linear']-baseline['linear']
    body = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SimSiam recalibrated sweep results</title><style>
body{{font:17px/1.5 Arial,sans-serif;color:#193247;max-width:1450px;margin:35px auto;padding:0 22px}}
img{{width:100%;height:auto}}h1{{font-size:32px}}h2{{margin-top:30px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:10px 14px;border-bottom:1px solid #dce5ed;text-align:right}}th:first-child,td:first-child{{text-align:left}}
.note{{background:#E8F4F2;padding:18px 22px;border-radius:8px}}a{{color:#19577e}}</style>
<h1>All nine SimSiam checkpoints recalibrated and re-evaluated</h1>
<div class="note">No 200-epoch SSL training was repeated. Every learned parameter remained bitwise unchanged;
only backbone BatchNorm running-state buffers were recalibrated. Original checkpoints and failed evaluations are preserved.</div>
<p>The highest frozen linear validation score is <strong>{best['linear']:.2f}%</strong> at
<strong>LR {best['lr']:g} / weight decay {best['wd']:g}</strong> (peak LR × WD = {best['product']:g}).
The branch baseline scores {baseline['linear']:.2f}%, a difference of {delta:.2f} percentage points.
This is a single-seed validation sweep; small differences do not establish a repeatable advantage.</p>
<p>The {len(best_group)} settings with peak LR × WD = {best['product']:g} score
{min(r['linear'] for r in best_group):.2f}–{max(r['linear'] for r in best_group):.2f}%.
The other tested combinations score {min(r['linear'] for r in other_groups):.2f}–{max(r['linear'] for r in other_groups):.2f}%.
This identifies a useful region within this sweep. The product alone does not fully determine performance:
LR 0.06 / WD 0.001 and LR 0.12 / WD 0.0005 share a product but score differently.</p>
<img src="simsiam_bn_recalibrated_sweep.svg" alt="Nine SimSiam learning-rate and weight-decay settings after training-only BatchNorm recalibration">
<h2>Copyable results</h2><table><thead><tr><th>Peak LR × WD</th><th>Peak LR</th><th>Weight decay</th><th>Validation k-NN</th>
<th>Validation linear</th><th>Effective rank</th><th>Original failed linear</th></tr></thead><tbody>{''.join(table)}</tbody></table>
<h2>Protocol and checks</h2><p>One CPU forward pass over the existing 45,000-image fit partition recomputed backbone BN statistics
with PyTorch update_bn, deterministic unaugmented CIFAR-100 normalization, and batch size 256. Calibration used no labels,
held-out validation images, or official test images. Frozen evaluation used the same 5,000 held-out training images (split seed 661),
100-epoch SGD linear probe (LR 0.1, batch size 1024, probe seed 0), and k-NN (k=20, temperature 0.07).</p>
<p>The baseline pilot is reused. The other eight checkpoints use the same protocol, with two four-thread CPU processes at a time.
All source files passed cloud size/MD5 checks. Each recovery verified learned parameters were unchanged, only 60 backbone BN buffers
changed, source SHA-256 remained unchanged, and BN state did not adapt during held-out feature extraction.
Saved repaired states were reloaded and checked. Repaired checkpoints and frozen features remain in the local output folder.</p>
<h2>Interpretation limits</h2><p>These are post-training recalibrated results, not reconstructed historical EMA statistics or proof of
equivalence to error-free TPU training. The original native TPU BN defect still needs isolation. Projector BN statistics remain
unrepaired; these checkpoint copies are for frozen-backbone evaluation. The original evaluation extracted features on TPU;
recalibrated extraction is on CPU. Both use the fixed CPU linear probe.</p>
<p>SSL pretraining used all 50,000 training images without labels. The 5,000-image split is held out from calibration and supervised
probe fitting, not from SSL. It is not the official CIFAR-100 test set. No 1%/10% label probes were run. The supplied SimCLR table
uses test-set probes and cannot be compared numerically as though it used this protocol. Peak LR × WD is a descriptive grouping,
not a complete measure of momentum SGD regularization.</p>
<p><a href="simsiam_bn_recalibrated_sweep.png">PNG</a> · <a href="simsiam_bn_recalibrated_sweep.svg">SVG</a> ·
<a href="table-data.json">Structured data</a></p></html>'''
    (args.output/'index.html').write_text(body)
    print(json.dumps({'rows': len(rows), 'best': best, 'baseline': baseline}, indent=2))


if __name__ == '__main__':
    main()
