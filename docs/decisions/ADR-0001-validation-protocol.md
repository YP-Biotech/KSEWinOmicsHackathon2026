# ADR-0001 — Validation protocol: grouped CV and one scoring implementation

- **Status:** accepted
- **Date:** 2026-12-19
- **Owner:** — (claim this)
- **Affects:** `src/ires/scoring.py`, `src/ires/validation.py`, `scripts/run_cv.py`

## Context

Several people are working in parallel, mostly through AI agents, and the organizers score us with
a published formula. Two things will sink us if we get them wrong, and both are cheap to get right
on day one.

**Leakage.** The training set is 1,686 sequences in **1,522 sequence-identity clusters**. A random
split puts near-duplicates on both sides of the fold boundary. Every model then looks better than
it is, and we pick the wrong one — the error is invisible locally and only shows up on the
organizers' benchmark, when it is too late.

**Incomparable numbers.** If each person writes their own metric, two teammates report 0.61 and
0.58 from different splits and the comparison means nothing. The entire value of a shared
leaderboard depends on every row coming from identical code and identical folds.

The scoring formula is published in `Submission/scoring_leaflet.pdf`, so we can compute our own
score locally. We confirmed our reading of it: `κ` recomputes exactly as the mean log2 of the
training actives (0.8518 / 1.0658 / 0.6422).

## Options

| Option | For | Against |
|---|---|---|
| A. Everyone validates how they like | no setup cost | numbers not comparable; leakage near-certain |
| B. Shared harness, random KFold | comparable | leaks near-duplicates across folds |
| C. Shared harness, `GroupKFold` on `cluster` | comparable, no leakage | folds are uneven in size; slightly pessimistic |
| D. As C, plus a held-out cluster set never touched | strongest guard against overfitting the CV | loses ~20 % of an already small set |

## Decision

**Option C.** One implementation, one protocol, binding on everyone:

- `ires.scoring.score` is the only metric code in this repository. It implements all four automatic
  blocks exactly as published, including the `R_hi` / `R_lo` / `κ` constants, the restriction of
  blocks 2 and 3 to true actives, and the rejection of non-finite or non-positive ratios.
- `ires.validation.grouped_folds` is the only splitter: 5-fold `GroupKFold` on `cluster`, shuffled
  with seed `20260101`, so every team member gets identical folds.
- Report the **pooled out-of-fold** total. Also look at per-fold spread before believing a gain.
- Every scored run appends a row to `docs/results/leaderboard.csv` via `scripts/run_cv.py`.

Writing a second AUPRC, Spearman or RMSE anywhere in this repository is a pull-request rejection.
If the scoring code is wrong, fix it here, in one place, under a new decision record.

We rejected option D for now because 1,522 clusters is already small. Revisit it if the leaderboard
starts showing gains below the fold-to-fold spread — that is the symptom of overfitting the CV.

## Consequences

- Any model must expose a `PredictFn`: `(train, test) -> submission frame`. That shape is what the
  harness can score, and it is deliberately the same shape `scripts/predict.py` needs, so nothing
  has to be rewritten for submission day.
- Grouped folds are uneven in size, and one fold's total moves by around half a point on the
  composition baseline. Treat small differences as noise.
- Our local magnitude block is **optimistic relative to the benchmark**: `R_hi` is measured on the
  organizers' benchmark actives (0.4911 / 0.6976 / 0.3858) and is *lower* than the same quantity on
  our training actives (0.661 / 0.768 / 0.435). Their actives are tighter than ours. A magnitude
  score that looks adequate locally may be worse on the day.

## How we will know if this was wrong

If out-of-fold scores keep improving while per-fold variance stays as large as the gains, we are
tuning on the folds and need option D. If the organizers' score comes back far below our
out-of-fold number, the grouping was not strict enough — clusters are an identity threshold, and
homology below that threshold still leaks.
