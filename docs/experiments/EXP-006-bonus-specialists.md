# EXP-006 — Single-cell-type specialists for the bonus task

- **Date:** 2026-12-19
- **Author:** Ivan
- **Under decision:** ADR-0001, ADR-0004, ADR-0006
- **Command:** `python scripts/train_bonus.py --write`

## Hypothesis

Two claims, both testable:

1. Our existing per-cell heads already satisfy the bonus training rule (*"the model training set
   should include only the MPRA data for specified cell type"*), so the bonus is a packaging job
   rather than a modelling one.
2. The bonus has no discrimination block, so each specialist may fit its **own** output scale —
   free here, and forbidden in the main task, where per-cell scales cost 2.28 on block 4
   (ADR-0004). That should convert part of the 9 available points.

Claim 1 held. **Claim 2 failed, and the way it failed is the useful result.**

## Method

- `src/ires/models/specialist.py`: for each cell type, restrict training rows to those the cell
  actually measured (`training_rows`), fit the existing `two_stage_struct` pipeline, keep only that
  cell's head. Scales fitted in closed form on out-of-fold actives — the least-squares slope
  through the origin, which is the RMSE optimum.
- `ires.scoring.bonus_score` delegates to `score_arrays` and re-weights the three retained blocks to
  3 points each; it recomputes no metric of its own, per the contract.
- Same 5-fold cluster-grouped CV, `SEED = 20260101`.

Fitting the scale on out-of-fold predictions is honest here, unusually: blocks 1 and 2 are exactly
invariant to it, and block 3 reads 0 on training data at **every** scale. No reported number can be
inflated by the fit.

## Result (out of fold)

| Cell | permitted rows | AUPRC | ρ (actives) | accuracy | rank | magnitude | **bonus** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mtubes` | 1686 | 0.4974 | 0.2024 | 1.28 | 0.61 | 0.00 | **1.89 / 9** |
| `tcell` | 1686 | 0.7665 | 0.4781 | 2.15 | 1.43 | 0.00 | **3.58 / 9** |
| `hepa` | 1598 | 0.8593 | 0.4773 | 2.04 | 1.43 | 0.00 | **3.47 / 9** |

The organizers name the cell type, so we cannot choose: **1.89 worst case, 3.58 best, 2.98 mean.**

Claim 1 confirmed: for myotubes and T cells every row is measured, so the permitted training set is
the whole table and the specialist is **numerically identical** to the main model's head for that
cell. For hepatocytes it drops the 88 unmeasured rows, which the head already masked away. No head
has ever seen another cell type's measurements.

### Fitted scales, and why they earn nothing

| Cell | fitted scale | RMSE on actives | → fitted | `R_hi` | block 3 |
|---|---:|---:|---:|---:|---:|
| `mtubes` | 0.0096 | 1.1270 | **0.6603** | 0.4911 | 0.00 |
| `tcell` | 0.0229 | 1.2396 | **0.7614** | 0.6976 | 0.00 |
| `hepa` | 0.2457 | 0.4018 | 0.4018 | 0.3858 | 0.00 |

The lever is real — it nearly halves myotube RMSE — and it still scores nothing, for a reason that
closes the question rather than deferring it.

**`R_hi` is the κ-predictor's own RMSE.** So predicting κ for every sequence lands RMSE *exactly* on
`R_hi`, scoring exactly 0. Shrinking toward κ therefore approaches 0 from below and can never pass
it; the myotube and T-cell fits collapse to 0.0096 and 0.0229 precisely because their within-active
signal is too weak for anything else, and they land at 0.66 and 0.76 against ceilings of 0.49 and
0.70. Scaling cannot buy block 3. Only within-active ρ can.

That also reproduces the earlier projection by an independent route: with best achievable
`RMSE ≈ sd·√(1−ρ²)` and `sd ≈ R_hi`, hepatocytes at ρ = 0.477 project to 0.9 of 5 points, and the
block as a whole to about 1.9 of 15.

Hepatocytes are the exception worth noting: the fitted scale (0.2457) lands within 2 % of the shared
default (0.25), so the existing global scale was **already** near-optimal there, and its RMSE misses
the ceiling by only 0.016.

## Limitations

1. **The headline is uncertain by a factor of three.** The brief says the retained metrics are worth
   *"up to 3 extra points each"* and caps the bonus at 9. Three blocks at 3 points each is the only
   reading reaching exactly 9 for a single named cell type, so that is what `BONUS_POINTS` assumes.
   Under the alternative reading — 3 points per cell type — our figures become 0.63 / 1.19 / 1.16.
   Both readings rank models identically, so no decision here depends on it; only the headline does.
2. Scales were fitted on our training spread, not the benchmark's, which is tighter. The direction
   is right and the magnitude is approximate.
3. The specialist discards two thirds of each fit, because `structure_specialists.py` is Marko's
   under the ownership table and computes all three heads. A `cells=` parameter would fix that; it
   is his call, not mine, and the waste is compute only.

## Consequences

- The bonus deliverable exists and is reproducible: `--model specialist_{mtubes,tcell,hepa}`,
  whichever cell type the organizers name.
- **ADR-0006's estimate of ~7 realistic bonus points was wrong and is corrected to ~3.5.** The error
  was assuming near-full marks on the retained blocks; they are the main task's per-cell blocks
  rescaled, and we capture about 40 % of those. The ordering in ADR-0006 does not change —
  presentation at 15 is still the best return, and the bonus is still nearly free — but the total
  realistic target drops from ~63 to ~59.
- For Marko's block-3 task: **do not expect the global-scale sweep to score points.** It is already
  near-optimal for hepatocytes, and for the other two the optimum collapses toward κ and still reads
  0. Run it to bank hepatocytes' fraction of a point and to close the block with evidence, not in
  hope of more.
