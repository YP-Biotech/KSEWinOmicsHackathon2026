# ADR-0009 — A learned sequence representation (1D CNN), as a new view and not a new classifier

- **Status:** accepted (as a refusal; see Review)
- **Date:** 2026-12-19
- **Owner:** Andris (proposing); needs Ivan for the dependency question
- **Affects:** `src/ires/models/neural.py` (new), `environment.yml` (Ivan's), `scripts/predict.py:MODELS` (Ivan's)

## Context

Every model in the stage-2 pool — HistGradientBoosting, LightGBM, XGBoost, kNN-among-actives —
consumes the **same feature matrix**: k-mer counts plus ViennaRNA aggregates. They are different
estimators over one information source. The README is right that widening that pool has stopped
paying (`+1.57`, then `+0.06` at `p = 0.54`) and that selection bias grows with every candidate
compared on the same out-of-fold predictions (`-0.19` bounded at 8 candidates, pool now ~15).

A convolution over the one-hot sequence is not the sixteenth estimator over that matrix. It is a
different **view**: k-mer counting discards position, and the signal the README identifies as
unencoded is positional — myotube actives occupy a tight `618–820 nt` band against `327–949`
overall, and nothing in the current feature set represents where in a sequence a motif sits or how
far it sits from the 3' end.

That distinction is what this record turns on. If a CNN is just another classifier, ADR-0006 says
do not build it. If it is a new view, it is the only untried source of within-active ρ, which
ADR-0003 and ADR-0006 both name as the single remaining lever on 33 points.

Constraint that is not negotiable: **no GPU**, 2 CPU threads, and roughly 19 hours left.

## Options

| Option | For | Against |
|---|---|---|
| A. 1D dilated CNN on one-hot + explicit length channel | Positional motifs and length-conditioned structure, neither currently encoded. Small enough to train on CPU. Directly targets the myotube gap ADR-0007 reopened | New `torch` dependency on a submission path Ivan deliberately kept dependency-free. ~1.3k training sequences is thin for any learned representation |
| B. ConvNeXt-1D | Modern block design, better optimisation behaviour at depth | The binding constraint here is 1,522 independent clusters, not model capacity. Inverted bottlenecks and LayerNorm were tuned at ImageNet scale; at this n they add parameters, not signal. Admissible only as a block swap *inside* A, never as its own project |
| C. T-JEPA / self-supervised pretraining | Would learn a representation without labels; genuinely the right shape of idea | Needs a large unlabeled corpus and careful collapse-avoidance tuning. The payoff — a good RNA representation — is already purchasable for free from a pretrained RNA LM (RNA-FM, RiNALMo), which absorbed millions of sequences. Same bet, a fraction of the risk, and we have one evening |
| D. Positional k-mer features into the existing GBM | Captures most of A's information with zero new dependencies and no submission risk | Fixed bins are a cruder encoding than learned filters; cannot represent motif *spacing* |

## Decision

**Option A, scored as a feature view, with a pre-registered acceptance rule.**

1. Build `src/ires/models/neural.py`: dilated 1D CNN over one-hot, strided stem to keep CPU cost
   sane, attention pooling, an explicit length feature concatenated before the heads, and
   **three separate per-cell-type heads** (binding, ADR-0005/ADR-0007). Targets standardised per
   cell type inside each training fold so the multi-task loss is balanced; the 88 rows missing
   `hepa` are masked out of the `hepa` head only.
2. Score it two ways through `ires.validation.cross_validate` and `ires.scoring.score`, on the
   seeded folds, unchanged: **(a)** standalone, as a diagnostic on whether the positional view
   carries signal at all, and **(b)** as an extra input to the existing stage 1 / stage 2.
3. **Pre-registered acceptance rule, fixed before the first run.** Adopt only if *either*
   myotube within-active ρ exceeds **0.30** (today `0.185`), *or* the nested-audited total beats
   `two_stage_struct_xgb` by more than **+0.5**. A headline-only gain under `+0.5` is inside the
   selection bias this repository has already measured, and will be reported as a negative result.
4. **It does not join the stage-2 candidate pool.** Whatever happens, the pool stays at its current
   size for the purposes of ADR-0006's bias accounting.

**Not doing:** ConvNeXt as a separate model (B), T-JEPA (C). If the CNN shows the positional view
has signal but training is too unstable at this n, fall back to **D** rather than scaling the
network up.

## Consequences

- **Dependency risk, and it is Ivan's call.** `torch` is not in `environment.yml`, and the banked
  submission is deliberately `two_stage` — no ViennaRNA, nothing that can fail on the day. A neural
  model must **never** become the banked path. If it is adopted it ships as an additional candidate
  only, behind a working fallback.
- **It must fail loudly.** EXP-007 cost a reviewer a day because `_gbm` silently fell back off
  lightgbm. `neural.py` raises if `torch` is missing. It does not quietly substitute a GBM.
- CPU training is the real cost: expect minutes per fold, not seconds. If a 5-fold run cannot
  complete inside an hour, the architecture is too big — shrink it rather than waiting.
- Accepting this spends the evening of one person on a view that may carry nothing. The pre-
  registered rule is what makes that spend recoverable: a clean negative result on the positional
  view is worth recording, because it is the last untried information source and the presentation
  explicitly rewards measured limitations.

## Outcome (added after the run)

Measured in [EXP-011](../experiments/EXP-011-cnn-sequence-view.md): **20.29 / 75**, against 35.87
for `two_stage_struct_xgb` and 33.24 for the composition-only baseline. Myotube within-active ρ
came out at **0.045** against the pre-registered bar of 0.30 and the 0.185 the tabular models
already reach. The rule fired as written, so this is a refusal, not a deferral.

Two confounds are recorded in EXP-011 — the trunk is shared across anti-correlated cell types
(against ADR-0005), and early stopping fired around epoch 11 of 40 — and neither is large enough
to close a sevenfold gap. Recommendation to review: **reject**, keep both files as the measured
negative, and do not add `torch` to `environment.yml`.

## How we will know if this was wrong

If standalone CNN myotube ρ lands at or below the `0.185` the tabular models already reach, the
positional view carries nothing the k-mers were missing, and this closes rather than defers — write
it up and go back to ADR-0006 item 4. If it trains but fold variance exceeds the gain, that is the
same answer. Either way the number comes from `run_cv.py`, not from a training curve.

## Review (Ivan, 2026-12-19)

**Accepted as written, which means the CNN is rejected and `torch` does not enter
`environment.yml`.** The pre-registered rule is what makes this record worth keeping: the bar was
fixed before the first run, it fired, and the answer was taken. That is the difference between a
negative result and a sunk cost.

The dependency question was addressed to me, so to answer it explicitly: no. The banked path stays
`two_stage`, no ViennaRNA, nothing that can fail on the day. `neural.py` raising when `torch` is
absent is the right shape — after EXP-007 cost a day to a silent `HistGradientBoosting` fallback,
a loud failure is worth more than a working guess.

Both files stay in the tree as the measured negative, per the repository rule that a written-down
failure outranks a silent revert.
