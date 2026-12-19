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
| `mtubes` | 1686 | 0.4922 | 0.1933 | 1.26 | 0.58 | 0.00 | **1.84 / 9** |
| `tcell` | 1686 | 0.7678 | 0.4790 | 2.15 | 1.44 | 0.00 | **3.59 / 9** |
| `hepa` | 1598 | 0.8624 | 0.4923 | 2.06 | 1.48 | 0.00 | **3.54 / 9** |

The organizers name the cell type, so we cannot choose: **1.84 worst case, 3.59 best, 2.99 mean.**

Claim 1 confirmed: for myotubes and T cells every row is measured, so the permitted training set is
the whole table and the specialist is **numerically identical** to the main model's head for that
cell. For hepatocytes it drops the 88 unmeasured rows, which the head already masked away. No head
has ever seen another cell type's measurements.

### Fitted scales, and why they earn nothing

| Cell | fitted scale | RMSE on actives | → fitted | `R_hi` | block 3 |
|---|---:|---:|---:|---:|---:|
| `mtubes` | 0.2372 | 0.6605 | 0.6604 | 0.4911 | 0.00 |
| `tcell` | 0.2587 | 0.7610 | 0.7610 | 0.6976 | 0.00 |
| `hepa` | 0.2551 | 0.4006 | 0.4005 | 0.3858 | 0.00 |

**The lever does not exist.** All three fitted scales land within 6 % of the shared default of 0.25,
and RMSE moves in the fourth decimal. The default was already optimal for every cell type, and
block 3 still reads 0 everywhere, for a reason that closes the question rather than deferring it.

**`R_hi` is the κ-predictor's own RMSE.** So predicting κ for every sequence lands RMSE *exactly* on
`R_hi`, scoring exactly 0. Shrinking toward κ therefore approaches 0 from below and can never pass
it. Scaling cannot buy block 3 — only within-active ρ can — and here there is not even any slack to
take up, because the calibration ADR-0004 already chose sits at the RMSE optimum for all three cell
types.

> **Correction, 2026-12-19.** The first version of this record reported fitted scales of 0.0096,
> 0.0229 and 0.2457, and claimed the lever "nearly halves myotube RMSE, 1.127 → 0.660". Both were
> artifacts: `lightgbm` was not installed, so `structure_specialists.py` silently substituted
> `HistGradientBoostingRegressor`, whose predictions are far more dispersed and therefore do want
> heavy shrinking. With the real estimator there is nothing to shrink. The conclusion is unchanged
> and in fact stronger, since it no longer rests on a lever at all; the bonus totals moved by less
> than 0.1. `configs/bonus_config.json` has been rewritten -- the old scales would have shrunk
> myotube predictions to near-constant. See EXP-007 for the dependency fix.

That also reproduces the earlier projection by an independent route: with best achievable
`RMSE ≈ sd·√(1−ρ²)` and `sd ≈ R_hi`, hepatocytes at ρ = 0.492 project to about 0.9 of 5 points, and
the block as a whole to about 1.9 of 15.

Hepatocytes come closest to scoring: RMSE 0.4006 misses the ceiling of 0.3858 by only 0.015. That
gap is the entire remaining opportunity in block 3, and it needs better ρ, not better calibration.

## Limitations

1. **The headline is uncertain by a factor of three.** The brief says the retained metrics are worth
   *"up to 3 extra points each"* and caps the bonus at 9. Three blocks at 3 points each is the only
   reading reaching exactly 9 for a single named cell type, so that is what `BONUS_POINTS` assumes.
   Under the alternative reading — 3 points per cell type — our figures become 0.63 / 1.19 / 1.16.
   Both readings rank models identically, so no decision here depends on it; only the headline does.
2. Scales were fitted on our training spread, not the benchmark's, which is tighter. Since the fit
   reproduces the existing default to within 6 %, nothing turns on this.
4. Every number here was re-measured with `lightgbm`, `xgboost` and `ViennaRNA 2.8` installed. The
   first version of this record was not — see the correction above.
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
- **The block-3 scale sweep is cancelled, not deprioritised.** The default calibration is already at
  the RMSE optimum for all three cell types; there is no sweep to run. Block 3 is closed until
  within-active ρ improves.
