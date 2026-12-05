# SimSiam SGD tuning on the course TPU

David's initial experiment is a nine-run search on CIFAR-100, seed 0, based on
`infra/tpu-support` at `e488451077bc20e86f7c3db9f8fb4fdcf057da4e`.
The earlier SimCLR plan was replaced before any compute was reserved.

## Protocol

| Setting | Values |
|---|---|
| Peak learning rate | 0.03, **0.06 (baseline)**, 0.12 |
| Weight decay | 0.00025, **0.0005 (baseline)**, 0.001 |
| Optimizer | SGD, momentum 0.9, no Nesterov |
| Training | 200 epochs, batch 256, 10-epoch warmup then cosine decay |
| Architecture | CIFAR ResNet-18; existing SimSiam projector and predictor |
| Views/augmentations | Existing two-view recipe, unchanged |
| Checkpoints | Every five epochs and at the end of a pilot |

The nine Cartesian combinations vary only LR and weight decay. They explore
half and twice the baseline values. This is a modest search, not evidence of
global optimality. No temperature parameter applies to SimSiam.

The shared training defaults and SimSiam method config are not edited. The
branch's predictor shares the encoder's cosine schedule; this sweep preserves
that implementation. It does not test the constant-predictor-LR variant.

Do not interpret matched LR times weight decay as equivalent regularization
under momentum SGD. Batch size, schedule, optimizer state and gradients matter.

## Selection and evaluation

All 50,000 CIFAR-100 training images are used for SSL, without labels entering
the encoder loss. The existing detached online probe sees training labels for
monitoring, but is not used to rank candidates or initialize the frozen probe.

For each completed checkpoint, extract unaugmented training features and split
their indices into 45,000 probe-training and 5,000 validation examples, with
50 validation examples per class and split seed 661. This is a held-out split
for supervised probe fitting, not a held-out SSL image split. Standardization
statistics are fit on the 45,000 probe-training examples only.

Select the highest validation linear top-1 using a fixed 100-epoch CPU probe,
LR 0.1, batch 1024 and probe seed 0. Validation k-NN and backbone effective rank
are diagnostics. Rank is needed because projector standard deviation alone
can miss backbone collapse. The official 10,000-image test set is never loaded
by the sweep. Ties are broken by candidate ID; a winner is only declared after
all nine candidates have results. Single-seed differences are preliminary.

After selection, evaluate the baseline and selected checkpoint on the official
test set using the shared protocol. Decide on repeated seeds and additional
settings after examining runtime and validation gains. The sweep does not
automatically launch these extensions or reserve additional compute.

## Parallel execution

TorchTPU supports `TPU_VISIBLE_DEVICES`, set before importing torch. A four-chip
v6e-4 can run four independent one-chip workers; verify visibility and actual
concurrent operation on the allocated machine before launching full runs.
The coordinator uses threads to supervise fresh subprocesses and never imports
torch. It does not combine batches across chips or change the effective batch.

1. Verify `/mnt/group` is actually mounted and writable; do not use an ordinary
   directory on the ephemeral VM as persistent storage.
2. Install the repository and compatible native TorchTPU environment. Save
   `pip freeze`, hardware details and the git commit with experiment artifacts.
3. Download CIFAR-100 once before parallel workers start to avoid extraction races.
4. Run a one-epoch fake-data smoke test, including checkpoint serialization.
5. Run short pilots with the full 200-epoch schedule; inspect throughput before
   continuing. A pilot checkpoint resumes the same configuration and schedule.

```bash
python scripts/sgd_sweep.py plan

python -u scripts/sgd_sweep.py run --device tpu --chips 0,1,2,3 \
  --output /mnt/group/david/simsiam_sgd_tpu_v1 \
  --data-root /mnt/group/david/datasets \
  --max-runs 1 --stop-after-epochs 3

# Once the pilots pass, same command without the pilot limits resumes the sweep.
python -u scripts/sgd_sweep.py run --device tpu --chips 0,1,2,3 \
  --output /mnt/group/david/simsiam_sgd_tpu_v1 \
  --data-root /mnt/group/david/datasets

python scripts/sgd_sweep.py report --output /mnt/group/david/simsiam_sgd_tpu_v1
```

### Two separate one-chip machines

After four-chip capacity failed in all five allowed zones, David authorized
trying one-chip flex machines in up to two zones concurrently and keeping both
if successful. Four hours on two v6e-1 machines reserve $10.80 total at the
quoted rate. The overall spending cap remains $21.60, with no automatic renewal.
For subsequent allocations, David shortened the pending-request limit to five
minutes: cancel a request still pending at that point and try the next allowed
zone. Keep ready machines, with at most two requests/machines open concurrently.

Use a separate output directory per machine and the same data path and spec:

```bash
# Host 0 receives five candidates; host 1 receives four. Set both arguments
# consistently, substituting 1 and /host1 on the second machine.
python -u scripts/sgd_sweep.py run --device tpu --chips 0 \
  --shard-index 0 --shards 2 \
  --output /mnt/group/david/simsiam_sgd_tpu_v1/host0 \
  --data-root /mnt/group/david/datasets

# After both hosts finish, combine only matching manifests. No winner is
# declared from the partial results of either host alone.
python scripts/sgd_sweep.py report \
  --output /mnt/group/david/simsiam_sgd_tpu_v1/host0 \
  --merge-from /mnt/group/david/simsiam_sgd_tpu_v1/host1
```

The same pilot limits can be added to either host command. The split is fixed
by candidate index, so two hosts cannot accidentally train the same candidate.

Checkpoints/configs are isolated by candidate. The immutable manifest rejects
changed settings in an existing output directory. A coordinator lock prevents
duplicate concurrent launches. Each candidate has a log and validation JSON;
worker status files distinguish training, validating, pilot pause and failure.
Failures halt that worker rather than silently skipping a candidate. Other
workers may finish their assigned candidates. Inspect failures before resuming.

Training checkpoints are atomically replaced, and resume validates the config,
restores optimizer/step and CPU random states, and accumulates training time.
Resume is not guaranteed bitwise identical with persistent data-loader workers
or TPU random state; interrupted runs must be identified in reported results.
Save runtime and reservation accounting separately: checkpoint training time
does not include provisioning, installation, evaluation or lost work after an
interruption. CPU probes also mean TPU elapsed time includes some idle compute.

## Cost gate and status

At the December 4 account check, the service quoted v6e-4 at $5.40/hour. Four
hours reserve $21.60. This is a reservation ceiling, not a measured estimate of
the time needed for all nine runs. Check current credit and quote again before
starting. No automatic renewals or larger sweeps are authorized. David initially
required flex-only allocation, then explicitly authorized trying on-demand after
the flex attempts below. The live on-demand quote was $2.70 per chip-hour:
two one-chip machines for four hours each reserve the existing $21.60 total cap.
Keep at most two machines and preserve the five-minute pending-request cutoff.
On a zero-cost capacity failure, try each permitted zone once before reporting
that allocation is blocked. The cap applies across attempts, not per retry.

Initial December 4 flex-only outcome: no TPU was allocated. All five four-chip attempts failed
for capacity; three one-chip attempts failed, and the final two pending
one-chip attempts were cancelled at the requested five-minute cutoff. Reported
compute usage was $0.00 and no requests remain active. No native TPU smoke test,
throughput measurement, or CIFAR training ran. The runner passed local tests
and an end-to-end fake-data check. See the
[allocation audit](simsiam-tpu-allocation-2026-12-04.json) for the exact scope.

The subsequent authorized one-chip on-demand attempts also produced no usable
host. `us-central1-b` reported a TPU-family quota of zero; the other four zones
reported exhausted capacity. Four requests briefly appeared as running without
SSH access. After reconciliation, the broker reported $0.3321 total usage, and all five attempts are
closed. The final two reservations were shortened to 3.9 hours to account for
the earlier reported charges within the $21.60 cap. See the
[on-demand audit](simsiam-tpu-on-demand-2026-12-04.json). Course infrastructure
quota/capacity must be resolved before native TPU verification or training can run.

Two later flex retries in `us-east5-a` and `us-east5-b`, starting around
22:09 and 22:57 UTC, each requested one chip per zone concurrently. Neither
retry produced a usable host within five minutes. All four pending requests
were cancelled and are closed, with $0.00 additional reported usage. The latest
closure was verified at 23:04 UTC; the task total remains $0.3321. No training
has started and no allocation requests remain active.
See the [flex retry log](simsiam-tpu-flex-retries-2026-12-04.json).

### Five-hour availability monitor

David subsequently requested all-zone one-chip flex checks, with at most two
requests open concurrently, repeated hourly for five hours. The bounded local
monitor started at **18:16:42 EST on December 4**. It originally scheduled six rounds:
the immediate check and retries at 19:16, 20:16, 21:16, 22:16 and 23:16 EST.
The last round can take another 15–25 minutes to finish its zone checks and
cleanup. Only the first round ran; the capacity-success stop condition skipped
all later rounds, as detailed below.

Each round tries `us-east5-a`, `us-east5-b`, `us-central1-b`, `europe-west4-a`
and `southamerica-west1-a`. A host counts as usable only after an SSH check
succeeds. Requests without usable access are cancelled after five minutes;
their slots are reused only after the broker confirms a terminal state. If
two hosts become usable, remaining zone attempts are skipped. If a round finds
one or two usable hosts, all later hourly rounds are skipped. Kept hosts retain
their original four-hour reservation; no renewal or on-demand switch occurs.
The broker quote currently also specifies cleanup after 30 idle minutes.

The monitor checks fresh quotes and cumulative task costs against the existing
$21.60 cap. Pending and running reservations count at their full quoted amount,
and other open account sessions count toward the two-request limit. It stops
new allocations on uncertain API responses, accounting problems or rejected
quotes, and attempts to clean up its own outstanding requests. API outages can
prevent confirmed cleanup; such failures are recorded for manual inspection.

Implementation: `scripts/tpu_capacity_watch.py`, with eight no-network tests
covering timing, concurrency, costs, mode and successful/unsuccessful rounds.
Together with the existing sweep tests, **16 tests passed** before launch.
It runs under `caffeinate -i` to prevent idle sleep and sends local macOS
notifications on SSH success and completion. Keep the Mac powered on, online
and its lid open. It does not survive a reboot, and missed rounds more than
five minutes late are skipped instead of being replayed in a burst.

This process tests availability and keeps verified hosts; it does not launch
training. Native TPU environment setup, a smoke test and a timed pilot remain
required before the prepared SimSiam sweep can run.

Live local artifacts are under
`output/simsiam-tpu-sweep-2026-12-04/hourly-flex-20261204T231613Z/`
in the parent Project workspace. `status.json` records the schedule, attempts,
cost and active IDs; `events.jsonl` and `monitor.log` record transitions.
Create an empty `STOP` file in that directory to cancel this monitor's active
requests and stop future rounds. A shared lock prevents a second monitor from
running concurrently; never restart into an existing status directory blindly.

Hourly-monitor outcome (verified 20:21 EST, December 4): all five zones were attempted
in round one. `europe-west4-a` became SSH-accessible at 18:26 EST. The other
four attempts failed or were cancelled without usable access. The monitor
stopped at 18:28 after finding that host; it did not run the later hourly rounds.
The Europe session ended at 19:14 EST. The broker reports no termination reason,
so idle cleanup is plausible but not confirmed. No TPU smoke test or training
ran: the availability monitor had no automatic setup/training handoff.

The successful allocation incurred $1.1025 in reported usage; cumulative task
usage is $1.4346. There are no active or pending sessions and no monitor remains
scheduled. The original `status.json` preserves the monitor's exit snapshot;
`live-status.json` records the subsequent broker verification and closure.
See the [updated allocation audit](simsiam-tpu-flex-retries-2026-12-04.json).

### Training launch attempt at 20:23 EST

After David requested starting training on any available host, all five zones
were tried again, with Europe first and at most two one-chip flex requests open.
Europe, both East US zones, and South America remained unavailable until their
five-minute cutoffs and were cancelled. Central US rejected the request with
`ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS`. No host exposed usable SSH, so
environment installation, the native smoke test and training could not begin.

At 20:36 EST, every request was verified closed. This attempt added $0.00 in
reported usage; cumulative task usage remains $1.4346. No allocation monitor or
training process is running. The nine-candidate SimSiam SGD protocol is unchanged.
Local records are in
`output/simsiam-tpu-sweep-2026-12-04/training-launch-20261205T012330Z/`.

### Active training handoff, starting 20:40 EST

David authorized another five hours of hourly checks and explicitly asked the
assistant to stay active and start training as soon as a host is available.
The allocation checks began at 20:40 EST, with hourly rounds through 01:40 EST.
The same flex-only, two-host, five-minute pending cutoff and $21.60 cumulative
budget apply. Prior reported usage is $1.4346.

The assistant remains responsible for immediate SSH inspection, verified
persistent storage, isolated runtime installation, a native smoke test and a
short pilot before launching the prepared 200-epoch runs. A separate local
`scripts/tpu_training_guard.py` provides a fallback: it releases only this
monitor's hosts if setup is not acknowledged within three minutes of discovery,
setup/smoke/pilot exceeds twenty minutes, the handoff is marked failed/done, or
the known training PID is confirmed to have exited. SSH transport failure alone
does not prove that training stopped. The guard never allocates or renews a host
and prevents idle sleep while active. Its timing and state tests, the allocator
tests, and the sweep tests passed together: **21 tests**.

Handoff markers are written atomically as `training-handoff-SESSION.json` in
the monitor directory. They record phase, setup start time and, once launched,
the remote training PID. Runtime installation and the TPU smoke test have not
yet been verified on hardware; this is an active attempt, not a training result.
If setup fails, release the host and investigate before allocating again.

The current monitor directory is recorded in
`output/simsiam-tpu-sweep-2026-12-04/current-active-training-watch.txt` in the
parent workspace. `status.json` records allocation state and
`training-guard-events.jsonl` records guard decisions. The assistant must verify
live broker state after the monitor exits; its exit snapshot can become stale.

David stopped this attempt at approximately 20:59 EST on December 4. Only the
first all-zone round ran; it found no usable host. The stop request cancels the
remaining hourly checks. The live broker check at 20:59 EST showed no active
reservations; no training had started. Reported cumulative usage remains
$1.4346, with no additional usage in this attempt. The setup-and-launch helper
was preserved as an unlaunched local draft in the monitor's `drafts/` directory;
it has not been verified on a TPU. Resume only on David's instruction.

### Four-chip retry at 21:33 EST

David requested one more all-zone check for a four-chip host and training if
available. This is one pass, not a restart of the hourly schedule. The monitor
now accepts an explicit shape, duration, zone order and concurrency limit;
the original one-chip defaults remain unchanged.

With $1.4346 already reported against the $21.60 task cap, this attempt requests
one `v6e-4` flex host at a time for 3.7 hours: a $19.98 reservation at the quoted
$5.40/hour rate. Zones are Europe, East US b, East US a, South America, then
Central US. Requests without usable SSH are cancelled at five minutes; the
first usable host stops the search. The prepared sweep can then use independent
workers on chips `0,1,2,3` after hardware and checkpoint checks.

For a usable host, set the handoff marker's `stop_by_timestamp` to the allocation
request time plus 3.6 hours, allowing cleanup time within the reserved budget.
The guard releases a host at this deadline even if its training PID remains
alive. It also retains the three-minute handoff and twenty-minute setup limits.
The allocation, guard and sweep checks passed together: **25 tests**.
This entry records the launch protocol; hardware availability and training
outcomes must be verified separately. Local state is identified by
`output/simsiam-tpu-sweep-2026-12-04/current-fourchip-training.txt`.

Verified outcome at 21:57 EST: no four-chip host became usable. Europe, both
East US zones and South America remained unavailable through their five-minute
windows and were cancelled. Central US rejected its request for exhausted
capacity. All five requests are closed, and both the monitor and training guard
have exited. No native TPU smoke test or training ran. This attempt added $0.00
in reported usage; the task total remains $1.4346. See the
[four-chip retry audit](simsiam-tpu-fourchip-retry-2026-12-04.json).

At David's request, the same four-chip all-zone pass was repeated from 22:58
to 23:22 EST. It again produced no usable host: four requests reached their
five-minute cutoffs and were cancelled, while Central US rejected its request
for exhausted capacity. A fresh broker check at 23:22 EST confirmed all five
requests closed and $0.00 additional reported usage. Training and the native
TPU smoke test did not start. The monitor and guard exited; cumulative reported
usage remains $1.4346. See the
[22:58 retry audit](simsiam-tpu-fourchip-retry-2026-12-04-2258.json).

References: [course service](https://ece661-26fa-tpu.github.io/#/docs/tpu),
[TorchTPU visibility API](https://torchtpu.readthedocs.io/en/latest/api_reference/).

### Successful four-chip launch, December 5 at 00:19 EST

The next requested flex pass succeeded in its first zone, `europe-west4-a`.
The four-chip host became SSH-accessible at 00:23:52 EST, so no other zone was
requested. This is a live training launch, not completed sweep results.

The actual host runs Ubuntu 22.04.5. A user-local Python 3.12.16 environment
uses CPU PyTorch 2.15.0, torchvision 0.29.2, TorchTPU 0.3.0, and libtpu 0.0.54.
All four chips passed simultaneous tensor checks with one visible device per
process. The SimSiam fake-data smoke test completed two training steps, saved
finite CPU checkpoint tensors on the verified shared mount, and resumed
successfully. Training uses TorchTPU deferred-and-fused eager execution and
tcmalloc; the model, objective, augmentation settings, and SGD grid are unchanged.

Each of the first four candidates then completed a three-epoch CIFAR-100 pilot
in 47.5–48.6 training seconds, including initial compilation. The full sweep
resumed those checkpoints at 00:38 EST. At the 00:41 EST snapshot, all four
candidates had completed eight or nine epochs with finite metrics and a saved
epoch-five checkpoint. Nine candidates are planned; no 200-epoch run or final
validation result was complete at that snapshot. Early speed is encouraging,
but does not guarantee that all training and validation will finish in this
reservation.

The source used by the TPU is commit
`9e354e27d395be3d5d0a0c00a0fff0f0fd363a4d`. Artifacts are under
`/mnt/group/david/simsiam_sgd_tpu_fourchip_20261205T051917Z`; checkpoints are
saved every five epochs. At launch, the local guard was set to release the host
when its tracked training process exited, or at **03:55:18 EST / 08:55:18 UTC**. An independent
remote timeout initially bounded the training process to the same deadline. No automatic
renewal is enabled. Reported new usage at 00:41 EST was $1.71; the cumulative
task total was $3.1446 at that time, and continues to increase while running.
The original $21.60 task cap applied at that launch snapshot. See the later
shutdown-policy change below.

See the [launch and progress audit](simsiam-tpu-training-launch-2026-12-05.json).
It records a point-in-time snapshot; query the broker and training logs for
current state. Local runtime logs, exact setup/launch shell scripts, the sweep
manifest and guard handoff are retained in the parent workspace under
`output/simsiam-tpu-sweep-2026-12-04/fourchip-training-20261205T051917Z`.

### Completion-based shutdown authorized at 01:08 EST

David requested releasing the TPU when all nine existing runs finish, allowing
a modest overrun of the prior $21.60 budget. The assistant's 03:55 EST cutoff
has therefore been removed from both the local handoff and the remote timeout.
The guard remained running: its probe of the actual training coordinator was
observed before removing only the timeout wrapper. A disposable-process check
verified that this operation preserves the child process. The original training
coordinator and its workers continued without restarting; six guard tests passed,
and the actual updated handoff was checked to allow live training past the old
deadline while still releasing the host after confirmed process exit.

The guard now releases the host when the sweep coordinator exits after all nine
training and validation jobs, or on failure. This does not add experiments or
allocate another host. The **course service's independent expiry remains
04:11:19 EST / 09:11:19 UTC**. Its published CLI exposes start/list/stop, with no
supported in-place extension command found; removing our timer cannot override
that service expiry. The current completion estimate remains before it.

See the [shutdown-policy audit](simsiam-tpu-shutdown-policy-2026-12-05.json).

### Completed sweep and frozen-evaluation defect, December 5

All nine candidates completed 200 epochs / 39,000 steps and produced validation
records. The coordinator had exited by 03:08:25 EST; the guard released the TPU
and the broker recorded its end at 03:09:56 EST. Reported host cost was $15.03,
or $16.4646 including earlier attempts. Average training time was 48.07 minutes
per candidate. All nine final checkpoints remain in persistent group storage.

**Withhold hyperparameter selection from the raw ranking.** The highest recorded
frozen validation score was 8.78% at LR 0.03 / WD 0.00025; the remaining eight
were 1.00–1.48%. But all three inspected checkpoints (that raw winner, the branch
baseline, and LR 0.12 / WD 0.00025) had exactly zero running means and unit running
variances in every one of the 20 backbone BatchNorm layers, despite batch counters
of 39,000. Parameters were finite. On a CPU diagnostic using 512 training images,
the baseline's saved-statistics features were constant (effective rank 1.00);
switching to batch statistics with unchanged weights gave rank 280.75. The
high-LR / low-WD model similarly changed from about 1.00 to 293.17. These are
diagnostic sample ranks, not corrected validation scores. The runtime or
checkpointing operation responsible for the missing statistics is not isolated.

The earlier finite-output, checkpoint and resume smoke checks missed this
BatchNorm-state defect. The raw frozen scores do not establish training collapse
or a reliable LR/WD winner. The next step is to validate BatchNorm state updates
and persistence, then test training-only recalibration and repeat fixed frozen
evaluation. No recalibration, corrected full evaluation, or new TPU training was
performed during this results review. Do not replace evaluation with batch
statistics computed across held-out/test images.

The table follows the reference's LR × WD grouping and blue score shading, but
labels the actual evaluation: 45k fit / 5k held-out training images. This sweep
did not produce the reference's 1%, 10%, and 100% test-set probes. The online
probe column is explicitly a final-epoch training monitor.

- [Table PNG](simsiam-tpu-results-2026-12-05/simsiam_sgd_tpu_sweep.png)
- [Table SVG](simsiam-tpu-results-2026-12-05/simsiam_sgd_tpu_sweep.svg)
- [Full summary and copyable table](simsiam-tpu-results-2026-12-05/index.html)
- [Raw validation records, logs and diagnostic evidence](../results/simsiam_sgd_tpu_v1/)

The table is reproducible with `scripts/render_simsiam_tpu_table.py`. Retrieval
verified cloud-object sizes and MD5 hashes; local checks verified all nine configs,
the common validation split hash, finite 200-epoch logs, and final step counts.
The original ranking JSON is preserved verbatim; `provenance.json` records why its
selected candidate must not be treated as an approved hyperparameter choice.

### Baseline recovered without SSL retraining

A subsequent CPU-only pilot repaired the baseline checkpoint (LR 0.06 /
WD 0.0005) by recomputing only its backbone BatchNorm running statistics with
`torch.optim.swa_utils.update_bn`. Calibration made one pass over the existing
45,000-image fit partition, using deterministic unaugmented CIFAR normalization
and batch size 256. It used neither labels in the update nor any held-out/test
images. Encoder, projector and predictor parameters remained bitwise identical
to the original checkpoint. Only 60 backbone BN state buffers changed.

The original frozen evaluation was then repeated: the same 45k/5k split, seed
661, fixed 100-epoch SGD linear probe, k-NN settings and rank definition.

| Metric | Original raw TPU evaluation | Recalibrated CPU evaluation |
|---|---:|---:|
| Frozen linear validation top-1 | 1.00% | 61.50% |
| k-NN validation top-1 | 0.62% | 58.20% |
| Validation effective rank | 1.00 | 347.99 |

Calibration took 181 seconds; calibration plus extraction and evaluation took
375 seconds (about 6.25 minutes) on the local CPU, with no new TPU spending.
The original file's SHA-256 was unchanged. A separate reload check confirmed
that all learned parameters still matched the source and the saved repaired
checkpoint reproduced 512 cached feature rows bitwise exactly. The repair
script now also checks state equality after serialization before evaluation.

This proves that the baseline weights are recoverable for frozen-backbone
evaluation. The other eight candidates have not yet received this repair or
corrected evaluation. Apply one fixed calibration protocol to all nine before
selecting hyperparameters; preserve the raw table as the failed-evaluation audit.
The new results are a documented post-training recalibration variant, not an
exact reconstruction of the missing historical EMA statistics. The original
evaluation was on TPU and this pilot on CPU; the preceding same-device CPU
diagnostic independently showed the saved-statistics failure. The native TPU
state-update defect still needs isolation before future training.

Recovery does not prove equivalence to an error-free run. If the defect was limited
to stored running statistics, training-time BatchNorm still used batch statistics,
so the learned parameters may be unaffected. However, this pilot cannot rule out
other native TPU training defects. Recalibration estimates fresh statistics on
unaugmented fit images, rather than reconstructing the augmented training EMA.
Use the same calibration protocol for every candidate; direct comparisons with
other methods should also account for whether their checkpoints were recalibrated.

The repaired checkpoint is for frozen-backbone evaluation only: projector BN
statistics are not repaired. Files are stored locally under
`output/simsiam-bn-recovery-2026-12-05/baseline` in the parent workspace; large
checkpoints/features are not committed. See the
[pilot metrics](../results/simsiam_sgd_tpu_v1/recalibration_pilot/lr0.06_wd0.0005.json)
and [reload verification](../results/simsiam_sgd_tpu_v1/recalibration_pilot/reload-verification.json).

Reproduce with `scripts/recalibrate_simsiam_bn.py --checkpoint SOURCE --train-file
CIFAR_TRAIN --output NEW_OUTPUT`. The script preserves its source and refuses
to replace prior derived artifacts. Reference:
[PyTorch BatchNorm recalibration](https://docs.pytorch.org/docs/2.15/optim.html#torch.optim.swa_utils.update_bn).

### All nine checkpoints recalibrated and re-evaluated

The eight remaining checkpoints completed the same CPU-only protocol as the
baseline pilot. The two-worker batch took 59.85 minutes;
the earlier baseline was reused. No 200-epoch SSL run was repeated and no new
TPU reservation was created. All nine learned parameter sets and original
checkpoint files remained unchanged.

| Peak LR | Weight decay | Peak LR × WD | Linear validation | k-NN validation | Effective rank |
|---:|---:|---:|---:|---:|---:|
| 0.03 | 0.00025 | 0.0000075 | 27.28% | 18.04% | 5.60 |
| 0.03 | 0.0005 | 0.0000150 | 48.90% | 39.44% | 142.58 |
| 0.03 | 0.001 | 0.0000300 | 61.62% | 56.32% | 317.02 |
| 0.06 | 0.00025 | 0.0000150 | 47.28% | 38.52% | 136.04 |
| 0.06 | 0.0005 | 0.0000300 | 61.50% | 58.20% | 347.99 |
| 0.06 | 0.001 | 0.0000600 | 42.16% | 30.58% | 127.84 |
| 0.12 | 0.00025 | 0.0000300 | 61.36% | 58.68% | 363.85 |
| 0.12 | 0.0005 | 0.0000600 | 53.58% | 43.34% | 231.65 |
| 0.12 | 0.001 | 0.0001200 | 28.82% | 18.38% | 52.55 |

The highest observed frozen linear validation accuracy is
61.62% at LR 0.03 / weight decay 0.001.
The baseline is 61.50%, a difference of
0.12 percentage points.
The ranking records the observed validation maximum, not a confirmed improvement
across seeds. These are held-out training-validation scores, not official CIFAR-100
test scores or the 1%/10% label probes shown in the supplied SimCLR reference.

The three candidates with peak LR × WD = 0.00003 score 61.36–61.62%; the other
tested combinations score 27.28–53.58%. This is the strongest region in this
single-seed sweep. The product is not a complete predictor: the two settings at
0.00006 differ by 11.42 percentage points. The baseline remains competitive;
the 0.12-point maximum gain is insufficient evidence of a repeatable improvement.

All nine source files passed cloud size/MD5 verification. All nine checkpoints
had default saved statistics in all 20 backbone BN layers before repair. Each
recovery changed only 60 backbone BN buffers, checked learned parameters and
source-file SHA-256, and kept BN state fixed during evaluation. All repaired
checkpoint reload checks passed. The calibration partition, normalization,
batch size, split hash, probe configuration, and CPU/PyTorch versions matched
the baseline pilot. See the [combined verification](../results/simsiam_sgd_tpu_v1/recalibrated/verification.json).

The original failed evaluation records and ranking remain intact. The corrected
ranking and all nine metric records are in
[`results/simsiam_sgd_tpu_v1/recalibrated`](../results/simsiam_sgd_tpu_v1/recalibrated/).
Repaired model copies and frozen-feature caches are local under
`output/simsiam-bn-recovery-2026-12-05` in the parent workspace, with the pilot in
`baseline/` and the eight follow-ups in candidate-named directories. Large model
and feature files are not committed to GitHub; the original checkpoints remain
in the course bucket.

- [Corrected table PNG](simsiam-tpu-results-2026-12-05/recalibrated/simsiam_bn_recalibrated_sweep.png)
- [Corrected table SVG](simsiam-tpu-results-2026-12-05/recalibrated/simsiam_bn_recalibrated_sweep.svg)
- [Summary and copyable table](simsiam-tpu-results-2026-12-05/recalibrated/index.html)

`scripts/run_simsiam_bn_recovery.py` runs the eight follow-ups with bounded CPU
concurrency. `scripts/render_simsiam_bn_recovery.py` regenerates the corrected
table from the committed metrics. The qualifications in the baseline pilot
still apply: this is post-training BN recalibration, not a reconstruction of
error-free training. Projector BN state remains unrepaired, so use these copies
for frozen-backbone evaluation only. The native TPU BN defect still needs
isolation before future training.
