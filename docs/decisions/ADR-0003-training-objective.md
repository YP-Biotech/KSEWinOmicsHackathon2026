# ADR-0003 — Training objective: what we actually optimise

- **Status:** accepted
- **Date:** 2026-12-19 (accepted 2026-12-19 on EXP-002)
- **Owner:** Andris
- **Affects:** `src/ires/models/`

## Context

[EXP-001](../experiments/EXP-001-composition-baseline.md) scored a composition-only gradient
boosting model at **33.24 / 75** out of fold, and the breakdown is more informative than the total:

| Block | Points | Why |
|---|---|---|
| Accuracy | 12.99 / 21 | composition alone separates actives surprisingly well |
| Rank | 5.14 / 18 | weak ordering among actives (ρ = 0.07 / 0.31 / 0.47) |
| **Magnitude** | **0.00 / 15** | RMSE on actives 2.098 / 1.480 / 0.621 against `R_hi` 0.491 / 0.698 / 0.386 |
| Discrimination | 15.12 / 21 | cell-type offsets alone already rank Δlog2 well |

The magnitude failure is structural, not a tuning problem. The model minimises squared error over
all 1,686 sequences, where 87.7 % are inactive in myotubes, so it predicts near the global mean
(log2 well below 0). Blocks 2 and 3 are then scored **only on true actives**, whose mean log2 is
`κ` ≈ +0.85. The model is being judged on a subset it was never fitted to. An RMSE of 2.098 against
an `R_hi` of 0.491 is not close — it is four times the ceiling.

Note also that a constant predictor scores 0 on magnitude too, and the baseline matches it. There
are 15 points sitting untouched, and they are the most mechanical ones on the sheet.

## Options

| Option | For | Against |
|---|---|---|
| A. Keep one regressor on all sequences | simple | leaves 15 points on the table, as measured |
| B. Two stages: classify active / inactive, then regress magnitude **on actives only** | matches how the scoring is computed, block by block | the activity regressor sees only ~200 myotube actives |
| C. One regressor plus post-hoc recalibration of predicted actives towards `κ` | cheap, no retraining | a patch; will not fix rank (block 2) |
| D. Multi-task model: shared sequence encoder, per-cell-type activity heads + a difference head for block 4 | optimises blocks 1–4 jointly; block 4 gets an explicit target | most work; small data for a shared encoder |

## Decision

**Option B, implemented and measured** — see [EXP-002](../experiments/EXP-002-two-stage-model.md).
D remains the stretch goal.

Stage one ranks every sequence by probability of being active, which is what block 1 scores.
Stage two is fitted **only on the actives** of each cell type, which is exactly the population
blocks 2 and 3 score. Submit `2 ** (stage-two log2 prediction)`, ranked by stage one where the two
disagree — the submitted value has to serve as both the classifier score and the magnitude estimate,
and reconciling those two jobs in one number is itself a design question this decision has to
answer.

The risk flagged here — that with 207 myotube actives a magnitude regressor might be worse than
predicting `κ` — turned out to be real but survivable, and the fix was homology: on myotubes the
kNN-among-actives component beats the learned stage-2 model (within-active ρ 0.285 against 0.179),
so the tuned blend leans on it there (`kw = 0.5`) and not in the other two cell types (`kw = 0`).

The reconciliation question this decision raised — one submitted number serving as both the
classifier score and the magnitude estimate — was answered with a **logistic gate**:

```
final = p1 + alpha_c * sigmoid((p1 - q_c)/w_c) * (p2 - centre)
```

Stage 2 only moves sequences that stage 1 already ranks highly, so its extrapolations onto clearly
inactive sequences cannot corrupt the detection ordering. `alpha`, `q`, `w` and the stage-2 mix
weight are tuned per cell type by coordinate ascent **on the composite score**, not on MSE.

## Consequences

Measured (EXP-002): block 2 rose from 4.82 to 6.89, the total from 33.27 to 34.79 on the same
out-of-fold predictions. Under nested parameter selection the honest figures are 34.38 ± 0.60
against 33.50 ± 1.60 for stage 1 alone — a **real gain of +0.88**, with +0.41 of the headline being
selection bias. Modest, but it is the mechanism that makes blocks 2 and 3 reachable at all.

- The submitted ratio has to do double duty (ranking for block 1, calibrated value for block 3).
  The logistic gate is how we reconcile them; any change to it gets scored end to end with
  `ires.scoring`, not reasoned about.
- Block 3 stayed at 0.00 and will stay there until within-active ρ reaches roughly 0.6–0.7. Blocks
  2 and 3 are **one problem**: ranking within the actives. Treating them separately wastes effort.
- Block 4 stays unaddressed by option B: 15.12 of 21 already comes for free from per-cell-type
  offsets, and improving it needs real cell-type-specific features — ITAF expression from the
  extension RNA-seq is the natural source. That is a separate decision when someone claims it.

## How we will know if this was wrong

If stage two does not beat "predict `κ` for everything classified active" on the magnitude block,
drop it — the actives are too few to fit. If accuracy (block 1) falls when we split the stages, the
two-number reconciliation is losing more than the calibration gains.
