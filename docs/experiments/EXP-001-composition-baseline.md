# EXP-001 — Composition-only baseline, and the floor

- **Date:** 2026-12-19
- **Author:** repository setup
- **Commit:** `8138dd4`
- **Under decision:** ADR-0001
- **Command:** `python scripts/run_cv.py --model length_gc --note "composition only"`

## Hypothesis

Sequence composition alone — length, GC, mononucleotide frequencies — carries no real IRES signal,
so a model built on it should score near zero and give us a floor to beat.

**The hypothesis was wrong, and that is the useful part.**

## Setup

Two predictors, both scored with `ires.scoring` on 5-fold `GroupKFold` grouped on `cluster`,
seed `20260101`:

- `constant` — predict `κ_c` for every sequence, i.e. the mean log2 of the training actives.
- `length_gc` — `GradientBoostingRegressor` (sklearn defaults) per cell type on 7 features:
  length, A/C/G/T frequency, GC. Nothing about structure, taxonomy or ITAFs.

## Result

| Block | `constant` | `length_gc` |
|---|---|---|
| Accuracy | 0.00 / 21 | **12.99 / 21** |
| Rank | 0.00 / 18 | 5.14 / 18 |
| Magnitude | 0.00 / 15 | **0.00 / 15** |
| Discrimination | 0.00 / 21 | **15.12 / 21** |
| **Total** | **0.00 / 75** | **33.24 / 75** |

Per cell type for `length_gc`:

| cell | π | AUPRC | ρ (actives) | RMSE (actives) | `R_hi` |
|---|---|---|---|---|---|
| mtubes | 0.123 | 0.504 | 0.070 | 2.098 | 0.491 |
| tcell | 0.178 | 0.752 | 0.312 | 1.480 | 0.698 |
| hepa | 0.560 | 0.878 | 0.474 | 0.621 | 0.386 |

Per-fold totals: 33.63, 34.57, 33.66, 33.88, 32.90 — mean 33.73, sd 0.53. **A gain under ~1 point
is noise.**

## Verdict

Three findings, each of which should change what someone builds next.

**1. Composition is not a weak baseline — it is 44 % of the automatic points.** AUPRC of 0.878 in
hepatocytes from length and GC alone. Any future claim that a structure-aware model "works" has to
be measured against 33.24, not against zero. It is also a warning about the negative set
(ADR-0002): if composition separates actives this well *within* the MPRA distribution, it will
trivially separate real IRES from any external negatives that are not composition-matched.

**2. The magnitude block is untouched and mechanically losable.** RMSE 2.098 against an `R_hi` of
0.491 in myotubes — four times the ceiling. The cause is structural: the model minimises error
across all 1,686 sequences, 87.7 % of which are inactive in myotubes, so it predicts near the global
mean; blocks 2 and 3 then score it only on actives, whose mean log2 is +0.85. It is being judged on
a population it was never fitted to. This motivated ADR-0003. There are 15 points here and they do
not require better biology, only a target that matches the metric.

**3. Discrimination gives up 15 of 21 points for almost nothing.** Per-cell-type models with no
cell-type features already rank Δlog2 well, because each model learns that cell type's offset and
the differences inherit it. Good news for the score, but it means block 4 will **not** distinguish a
genuinely cell-type-aware model from this one. Anyone working on ITAF descriptors is chasing the
last 6 points, not the first 15 — worth knowing before spending a day on the RNA-seq extension.

## What to try next

- ADR-0003 stage two: fit magnitude on actives only. Check first whether it beats "predict `κ` for
  everything classified active" — that is the real floor for block 3.
- Dinucleotide and k-mer features (k = 3–6) before any structure prediction, to find out how much of
  the remaining signal is still composition.
- Dinucleotide-shuffle control (ADR-0002): if this model scores well separating positives from their
  own shuffles, it is reading composition, and so is everything built on top of it.
