"""Render verified raw sweep results, keeping the BatchNorm defect visible.

Uses Pillow (already supplied by torchvision). Does not alter metrics or checkpoints.
"""
from __future__ import annotations

import argparse
import html
import itertools
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


INK = "#193247"
MUTED = "#58718A"
BLUE = "#19577E"
W, H = 1700, 1190


def font(size, bold=False, mono=False):
    if mono:
        paths = ["/System/Library/Fonts/Menlo.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
    else:
        suffix = " Bold" if bold else ""
        paths = [f"/System/Library/Fonts/Supplemental/Arial{suffix}.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
                 else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size, index=1 if mono and bold and p.endswith('Menlo.ttc') else 0)
    raise RuntimeError("Install Arial or DejaVu Sans to render this table")


class Canvas:
    def __init__(self, title="SimSiam 3 by 3 TPU sweep: raw validation results with a BatchNorm warning"):
        self.im = Image.new("RGB", (W, H), "white")
        self.draw = ImageDraw.Draw(self.im)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
                    f'<title>{html.escape(title)}</title>',
                    '<rect width="100%" height="100%" fill="white"/>']

    def rect(self, x, y, w, h, fill, radius=0):
        self.draw.rounded_rectangle((x, y, x+w, y+h), radius=radius, fill=fill)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')

    def text(self, x, y, value, size=25, color=INK, bold=False, mono=False, align="left"):
        value = str(value)
        ft = font(size, bold, mono)
        width = self.draw.textlength(value, font=ft)
        px = x - (width/2 if align == "center" else width if align == "right" else 0)
        assert 0 <= px and px + width < W, (value, px, width)
        self.draw.text((px, y), value, font=ft, fill=color, anchor="lt")
        anchor = {"left": "start", "center": "middle", "right": "end"}[align]
        family = "Menlo,DejaVu Sans Mono,monospace" if mono else "Arial,DejaVu Sans,sans-serif"
        self.svg.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
                        f'font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}" '
                        f'dominant-baseline="text-before-edge">{html.escape(value)}</text>')

    def star(self, x, y, radius=9, color=BLUE):
        points = [(x+(radius if i%2 == 0 else radius*.42)*math.cos(-math.pi/2+i*math.pi/5),
                   y+(radius if i%2 == 0 else radius*.42)*math.sin(-math.pi/2+i*math.pi/5)) for i in range(10)]
        self.draw.polygon(points, fill=color)
        coords = ' '.join(f'{a:.2f},{b:.2f}' for a,b in points)
        self.svg.append(f'<polygon points="{coords}" fill="{color}"/>')

    def save(self, path):
        self.im.save(path.with_suffix(".png"))
        path.with_suffix(".svg").write_text("\n".join(self.svg + ["</svg>"]))


def shade(value, low, high):
    a, b = (241, 247, 251), (166, 209, 233)
    t = (value-low)/(high-low) if high > low else 0.5
    return "#" + "".join(f"{round(x+(y-x)*t):02x}" for x, y in zip(a, b))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted((args.results/"validation").glob("*.json")):
        r = json.loads(f.read_text())
        log = [json.loads(line) for line in (args.results/"training_logs"/(r["candidate"]+".jsonl")).read_text().splitlines()]
        o = r["config"]["optim"]
        assert len(log) == 200 and log[-1]["epoch"] == 199
        assert not r["test_set_accessed"] and r["fit_examples"] == 45000 and r["validation_examples"] == 5000
        rows.append(dict(candidate=r["candidate"], lr=o["lr"], wd=o["weight_decay"],
                         product=round(o["lr"]*o["weight_decay"], 10),
                         knn=100*r["validation_knn_top1"], linear=100*r["validation_linear_top1"],
                         rank=r["validation_effective_rank"], online=100*log[-1]["probe_acc"],
                         minutes=r["train_time_s"]/60))
    assert len(rows) == 9 and len({r["candidate"] for r in rows}) == 9
    rows.sort(key=lambda r: (r["product"], r["lr"]))
    metrics = ["knn", "linear", "rank", "online"]
    bounds = {k: (min(r[k] for r in rows), max(r[k] for r in rows)) for k in metrics}
    c = Canvas()
    c.text(45, 38, "SimSiam 3×3 sweep results", 55, bold=True)
    c.text(45, 116, "CIFAR-100  ·  Seed 0  ·  SGD  ·  200 epochs  ·  10-epoch warmup", 27, MUTED)
    c.rect(45, 166, 1610, 74, "#FFF2DF", 9)
    c.text(62, 178, "RAW RESULTS — EVALUATION ISSUE", 23, "#865516", bold=True)
    c.text(62, 211, "Invalid saved BatchNorm statistics confirmed in 3 checkpoints; withhold hyperparameter selection.", 22, "#865516")
    xs = [45, 280, 415, 645, 875, 1140, 1390]
    widths = [215, 115, 210, 210, 245, 230, 265]
    heads = [("Peak LR × WD", "grouped"), ("Peak LR", ""), ("Weight decay", ""),
             ("Validation", "k-NN top-1"), ("Validation", "frozen linear top-1"),
             ("Effective rank", "validation features"), ("Online probe", "train · final epoch")]
    for x, (top, bottom) in zip(xs, heads):
        c.text(x+7, 269, top, 23, bold=True)
        if bottom:
            c.text(x+7, 303, bottom, 19, MUTED)
    c.rect(45, 333, 1610, 2, "#DCE5ED")
    y = 347
    html_rows = []
    for product, grouped in itertools.groupby(rows, key=lambda r: r["product"]):
        group = list(grouped)
        gh = len(group)*64+(len(group)-1)*8
        c.rect(45, y, 215, gh, "#EFF4F8", 9)
        c.text(62, y+gh/2-23, f"{product:.7f}".rstrip("0"), 25, bold=True, mono=True)
        c.text(62, y+gh/2+13, f"{len(group)} setting" + ("s" if len(group)>1 else ""), 19, MUTED)
        for r in group:
            c.text(xs[1]+7, y+19, f'{r["lr"]:.2f}', 27, mono=True)
            c.text(xs[2]+7, y+12 if r["candidate"] == "lr0.06_wd0.0005" else y+19,
                   f'{r["wd"]:g}', 27, mono=True)
            if r["candidate"] == "lr0.06_wd0.0005":
                c.text(xs[2]+7, y+44, "branch baseline", 16, MUTED)
            for j, key in enumerate(metrics, start=3):
                low, high = bounds[key]
                c.rect(xs[j], y, widths[j], 64, shade(r[key], low, high), 9)
                win = abs(r[key]-high) < 1e-9
                if win:
                    c.star(xs[j]+22, y+32)
                value = f'{r[key]:.2f}' + ("%" if key != "rank" else "")
                c.text(xs[j]+widths[j]-16, y+19, value, 27, BLUE if win else INK,
                       mono=True, bold=win, align="right")
            html_rows.append("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in [
                f'{r["product"]:.7f}'.rstrip("0"), f'{r["lr"]:.2f}', f'{r["wd"]:g}',
                f'{r["knn"]:.2f}%', f'{r["linear"]:.2f}%', f'{r["rank"]:.2f}',
                f'{r["online"]:.2f}%']) + "</tr>")
            y += 72
        y += 10
    c.rect(45, 1050, 1610, 2, "#DCE5ED")
    c.text(45, 1072, "Frozen metrics: 45,000 fit / 5,000 held-out train images. No official test-set or 1% / 10% probes were run.", 21, MUTED)
    c.text(45, 1106, "Online probe is a training monitor, not frozen validation accuracy. CIFAR-100 chance accuracy: 1%.", 21, MUTED)
    c.star(54, 1150, 9)
    c.text(74, 1140, "Highest recorded value in column · Blue shading is relative within this sweep · 9/9 runs completed", 21, MUTED)
    c.save(args.output/"simsiam_sgd_tpu_sweep")
    payload = {"status": "raw_results_with_batchnorm_state_defect", "valid_for_hyperparameter_selection": False,
               "metric_scope": "45k fit / 5k held-out training validation; online probe is final-epoch training accuracy",
               "rows": rows}
    (args.output/"table-data.json").write_text(json.dumps(payload, indent=2)+"\n")
    diagnostic = json.loads((args.results/"cpu-feature-diagnostic.json").read_text())
    dr = []
    for r in diagnostic["checkpoints"]:
        a, b = r["modes"]["saved_eval_statistics"], r["modes"]["batch_statistics_diagnostic"]
        dr.append(f'<tr><td>{r["candidate"]}</td><td>20 / 20</td><td>{a["effective_rank"]:.2f}</td><td>{b["effective_rank"]:.2f}</td></tr>')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SimSiam TPU sweep results — evaluation issue</title><style>
body{font:17px/1.5 Arial,sans-serif;color:#193247;max-width:1450px;margin:35px auto;padding:0 22px}
img{width:100%;height:auto}h1{font-size:32px}h2{margin-top:32px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:10px 14px;border-bottom:1px solid #dce5ed;text-align:right}th:first-child,td:first-child{text-align:left}
.warning{background:#fff2df;padding:18px 22px;border-radius:8px}a{color:#19577e}.muted{color:#58718a}
</style><h1>SimSiam SGD sweep: completed runs, unreliable frozen evaluation</h1>
<p>All nine CIFAR-100 runs completed 200 epochs (39,000 steps), using four independent TPU workers.
Each run took about 48 minutes. The host was released at 03:09:56 EST on December 5; its reported cost was $15.03
($16.4646 including earlier allocation attempts).</p>
<div class="warning"><strong>Do not select hyperparameters from the raw ranking.</strong>
The saved BatchNorm means and variances are still 0 and 1 in every backbone BatchNorm layer of all three
inspected checkpoints, despite counters of 39,000 steps. This makes saved-statistics evaluation unreliable.
The precise runtime/checkpointing cause has not been isolated.</div>
<p>The highest recorded frozen validation score is 8.78% at LR 0.03 / WD 0.00025; the other eight scores are
1.00–1.48%. These are raw outputs, not trustworthy evidence that the first setting is best or that SimSiam failed to learn.</p>
<img src="simsiam_sgd_tpu_sweep.svg" alt="Nine-row table of raw SimSiam validation results and training online-probe accuracy">
<h2>Copyable raw table</h2><table><thead><tr><th>Peak LR × WD</th><th>Peak LR</th><th>Weight decay</th>
<th>Validation k-NN</th><th>Validation frozen linear</th><th>Validation effective rank</th><th>Online probe, train</th></tr></thead><tbody>
''' + "\n".join(html_rows) + '''</tbody></table>
<h2>Why the low scores are not a reliable method comparison</h2>
<p>Frozen evaluation uses 45,000 training images to fit the probe and 5,000 held-out training images for scoring.
The official test set was not used. The reference SimCLR figure contains a different evaluation protocol;
the 1%, 10% and 100% test-set probe columns were not generated by this sweep and are not filled in here.</p>
<p>The CPU check below uses only the first 512 CIFAR-100 training images, float32, and the same checkpoint weights.
Switching from the saved BatchNorm statistics to per-batch statistics changes the features substantially.
It is a diagnostic, not a corrected validation or test result.</p>
<table><thead><tr><th>Checkpoint</th><th>BN layers with default stats</th><th>Rank with saved stats</th>
<th>Rank with batch stats</th></tr></thead><tbody>''' + "\n".join(dr) + '''</tbody></table>
<p>In the branch baseline, saved-statistics features were constant on this sample (rank 1.00);
batch statistics produced rank 280.75. The high-LR / low-WD checkpoint similarly changed from about 1.00 to 293.17.
This supports a saved-statistics evaluation defect, rather than interpreting these raw ranks as proof of training collapse.
The checks covered three of nine checkpoints; the remaining six were not inspected this way.</p>
<p>The original smoke tests checked finite outputs, checkpoint saving, and resume. They missed this BatchNorm-state defect.
No new TPU training or corrected nine-run evaluation has been run during this results review.</p>
<h2>Next step</h2><p>Validate BatchNorm state updates and checkpoint persistence on the native TPU path. Apply
training-only BatchNorm recalibration to the existing checkpoints and rerun the fixed frozen evaluation, keeping corrected
results separate from these raw outputs. Do not use per-batch normalization across the validation/test set as a replacement protocol.</p>
<p class="muted">Source: the nine immutable validation JSONs and training logs in results/simsiam_sgd_tpu_v1;
training code commit 9e354e27d395be3d5d0a0c00a0fff0f0fd363a4d. All nine configs, the shared split hash,
200-epoch logs, and 39,000-step counts were verified. Retrieved files passed cloud-object MD5 checks.</p>
<p><a href="simsiam_sgd_tpu_sweep.png">Download PNG</a> · <a href="simsiam_sgd_tpu_sweep.svg">Download SVG</a> ·
<a href="table-data.json">Structured table data</a></p></html>'''
    pilot_file = args.results/'recalibration_pilot/lr0.06_wd0.0005.json'
    if pilot_file.exists():
        pilot = json.loads(pilot_file.read_text())
        recovery = f'''<h2>Subsequent baseline recovery: no SSL retraining</h2>
<p>LR 0.06 / WD 0.0005 recovered after one training-only BatchNorm calibration pass.
Learned parameters remained bitwise unchanged; the original checkpoint was preserved.</p>
<table><tr><th>Validation metric</th><th>Original TPU evaluation</th><th>Recalibrated CPU evaluation</th></tr>
<tr><td>Frozen linear top-1</td><td>1.00%</td><td>{100*pilot['validation_linear_top1']:.2f}%</td></tr>
<tr><td>k-NN top-1</td><td>0.62%</td><td>{100*pilot['validation_knn_top1']:.2f}%</td></tr>
<tr><td>Effective rank</td><td>1.00</td><td>{pilot['validation_effective_rank']:.2f}</td></tr></table>
<p>Calibration used the 45k fit partition only, without augmentation or labels; frozen evaluation used the same 5k
held-out partition. Calibration plus evaluation took {pilot['elapsed_seconds']/60:.2f} minutes on CPU.
Only this baseline has been repaired; the other eight candidates still need the same protocol.</p>
<p>This is a post-training recalibration variant. It does not reconstruct the moving averages an error-free training
run would have saved or prove numerical equivalence to that run. Comparisons should use a consistent calibration
protocol. The native TPU defect still needs isolation before further training.</p>
<p><a href="recalibration-pilot.json">Verified pilot metrics</a></p>'''
        page = page.replace('<h2>Next step</h2>', recovery+'<h2>Next step</h2>')
        (args.output/'recalibration-pilot.json').write_text(pilot_file.read_text())
    if (args.results/'recalibrated/ranking.json').exists():
        page = page.replace('<div class="warning">',
                            '<p><strong>Update: all nine checkpoints have now been recalibrated and re-evaluated.</strong> '
                            '<a href="recalibrated/index.html">View the corrected comparison</a>. '
                            'The original failed evaluations remain below for the audit trail.</p><div class="warning">')
        page = page.replace('No new TPU training or corrected nine-run evaluation has been run during this results review.',
                            'No new TPU training was run. A subsequent corrected nine-run evaluation is linked above.')
        page = page.replace('Only this baseline has been repaired; the other eight candidates still need the same protocol.',
                            'This was the initial baseline pilot; all eight remaining candidates have since received the same protocol.')
        page = page.replace('<h2>Next step</h2><p>Validate BatchNorm state updates and checkpoint persistence on the native TPU path. Apply\n'
                            'training-only BatchNorm recalibration to the existing checkpoints and rerun the fixed frozen evaluation, keeping corrected\n'
                            'results separate from these raw outputs.',
                            '<h2>Remaining infrastructure work</h2><p>Validate BatchNorm state updates and checkpoint persistence on the native TPU path. '
                            'Checkpoint recalibration and fixed frozen evaluation are now complete; corrected results remain separate from these raw outputs.')
    (args.output/"index.html").write_text(page)
    print(f"Rendered {len(rows)} verified rows to {args.output}")


if __name__ == "__main__":
    main()
