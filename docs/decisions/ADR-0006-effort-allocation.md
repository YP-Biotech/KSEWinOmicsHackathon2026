# ADR-0006 — Where we spend the remaining time

- **Status:** accepted
- **Date:** 2026-12-19
- **Owner:** Ivan
- **Affects:** what everyone works on next; no code

## Context

We are scored out of **99**, not 75: 75 automatic, 15 presentation, 9 bonus. We hold **34.2**, all
of it from the automatic blocks. Presentation and bonus are both at zero.

The points are not equally hard, and the blocks that look biggest are not the ones worth most per
hour. This record exists so nobody has to rediscover that individually, and so that the obvious
instinct — attack the 15-point block that reads 0.00 — gets stopped before it costs a weekend.

| block | max | captured | realistically reachable | why the rest is out of reach |
|---|---|---|---|---|
| B1 accuracy | 21 | 12.3 | ~15 | needs AUPRC → 1.0 |
| B2 rank | 18 | 6.4 | ~9 | each +0.1 of within-active ρ is only +0.6 pts per cell type |
| B3 magnitude | 15 | 0.0 | **~2** | see below — the block is a mirage |
| B4 discrimination | 21 | 15.4 | ~17 | already saturated by per-cell-type offsets |
| B5 presentation | 15 | **0.0** | ~13 | nothing stopping us but the work |
| Bonus specialist | 9 | **0.0** | **~3.5** | the retained blocks are the main task's per-cell blocks rescaled, and we capture ~40% of those (EXP-006) |

Realistic target **≈ 59 / 99**, and roughly 16 points of that gap need no modelling at all.

> **Correction, 2026-12-19.** The bonus row first read ~7 and was wrong: it assumed near-full
> marks on the retained blocks. Measured, the three specialists score 1.89, 3.58 and 3.47 of 9
> ([EXP-006](../experiments/EXP-006-bonus-specialists.md)), and the organizers choose the cell
> type, so we cannot pick the best. The ordering below is unchanged — presentation is still the
> best return and the bonus is still nearly free — but the target drops from 63 to 59.

The reachable figures for B1, B2 and B4 are judgement calls from the score formulas at our current
AUPRC and ρ (assume about +0.1 AUPRC and +0.15 ρ per cell type). The B3 figure is not a judgement
call; it falls out of the algebra.

### Why block 3 is a mirage

The best achievable RMSE on actives for a predictor with within-active rank quality ρ is
`sd·√(1 − ρ²)`, and the benchmark's spread is bounded by `R_hi`, since
`R_hi² = Var_bench + (mu_bench − κ)²`. Scoring even half of block 3 in hepatocytes would need
ρ ≈ 0.85 against today's 0.50; in myotubes the requirement is far worse. Measured projection at
current ρ: **1.86 of 15** (`scripts/analyze_calibration.py`, reproducing Andris's independent
estimate in EXP-002).

About 1 of those 2 points comes from a configuration change rather than a model: shrink harder
than CV suggests, because the benchmark actives sit tighter around κ than ours do.

## Options

| Option | For | Against |
|---|---|---|
| A. Keep pushing the automatic blocks | it is the interesting work | ~10 points for the whole remaining effort |
| B. Presentation and bonus first, then modelling | ~20 points at a fraction of the cost | feels like not doing the task |
| C. Chase block 3 because it reads 0.00 | the biggest-looking gap | worth ~2 points; the failure mode this record exists to prevent |

## Decision

**Option B**, in this order. Do not start a later item while an earlier one is unfinished.

1. **Bank a submission today.** Run `scripts/predict.py` end to end, check the output against
   `Submission/submission_template.csv`, commit the result. Until this is done our score is 0, not
   34.2 — this outranks every other item here, including anything that would raise the score.
2. **Presentation (15 pts).** Our strongest asset, and the brief explicitly rewards "an explicit
   list of limitations and failure modes". We can *measure* ours, which is rare: the
   dinucleotide-shuffle control landing at exactly 0.500; the hepatocyte head being
   composition-only; performance holding on low-homology sequences, which is the actual screening
   regime; nested selection showing our own 34.8 was really 34.4. Lead with what we proved we
   cannot do.
3. **Bonus (~3.5 of 9 pts) — nearly free, and now done.** `TwoStageCell.fit` takes one cell type's labels and
   sequence-only features, so **our heads are already single-cell specialists**. The only quantity
   shared across cell types is the global calibration `scale`. The bonus therefore needs the four
   blend parameters plus that scale re-tuned on the three-block objective for the named cell type,
   with block 4 dropped. An afternoon — and it was: see
   [EXP-006](../experiments/EXP-006-bonus-specialists.md). The scale turned out to earn nothing,
   for a reason that closes block 3 rather than deferring it: `R_hi` *is* the κ-predictor's RMSE,
   so shrinking toward κ approaches 0 points from below and can never pass it. Only within-active
   ρ can buy block 3.
4. **Modelling, in this order:** within-active ranking for myotubes and T cells via structure
   features; the shrinkage change for block 3; a dedicated classifier rank-blended into stage 1
   for block 1.

**Explicitly not doing:** block 4 refinement (15.4/21 from offsets alone), ITAF descriptors from
the RNA-seq extension (chases block 4 — the most appealing-looking work on the board and worth
about 5 points), and any direct assault on block 3.

## Consequences

- Two people can work in parallel from day one: presentation and bonus touch nothing modelling
  touches.
- Expect structure features to help myotubes and T cells and do nothing for hepatocytes (EXP-004).
  Judge them per cell type, not on the total.
- **Tuning debt is now a real risk.** We carry +0.41 of measured selection bias, and it grows every
  time someone optimises against the same folds. Anything that tunes more than a couple of
  parameters gets a nested check before its number goes in the status table.

## How we will know if this was wrong

If the presentation and bonus come in well under 13 and 7, the cheap points were not as cheap as
claimed and the balance shifts back to modelling. If anyone gets within-active ρ above ~0.8 in any
cell type, block 3 stops being a mirage for that cell type and this record should be reopened.
