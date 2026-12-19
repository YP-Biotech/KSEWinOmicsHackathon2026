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

1. ~~**The headline is uncertain by a factor of three.**~~ **Resolved by the organizers.**
   `BonusTaskDescription.md` states "accuracy, activity rank, and activity magnitude, up to 3 extra
   points each — up to 9 bonus points in total", confirming the three-blocks-at-3-points reading
   this record assumed. The figures above stand as written.
2. Scales were fitted on our training spread, not the benchmark's, which is tighter. Since the fit
   reproduces the existing default to within 6 %, nothing turns on this.
3. The specialist discards two thirds of each fit, because `structure_specialists.py` is Marko's
   under the ownership table and computes all three heads. A `cells=` parameter would fix that; it
   is his call, not mine, and the waste is compute only.
4. Every number here was re-measured with `lightgbm`, `xgboost` and `ViennaRNA 2.8` installed. The
   first version of this record was not — see the correction above.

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


---

## Update: the organizers named the cell type (2026-12-19)

`BonusTaskDescription.md`, pulled from `upstream/main`, settles three things this record had to
guess at:

1. **The cell type is human hepatocytes (`hepa`).** So the relevant figure is **3.54 / 9**, not the
   1.84 worst case — we got the better end of the three. `specialist("hepa")` is the deliverable.
2. **The scoring reading was right**: three blocks, 3 points each, discrimination dropped.
3. **The training restriction matches `training_rows` exactly**, including the 88 sequences with no
   hepatocyte measurement.

And it adds something no amount of local work would have found:

> *"If you do not manage to build a specialized model that performs better than your general one,
> you lose nothing. In that case the hepatocyte predictions from your main-task submission will be
> used to score the bonus points instead."*

**The bonus is unconditional.** We collect roughly 3.5 points for the hepatocyte column we were
submitting anyway, whether or not the specialist is used. That removes the only argument for
shipping the specialist as a separate artefact, and reduces the remaining question to a comparison:
is the specialist's hepatocyte column better than the general model's? Since the two share a
pipeline and differ only by the 88 rows the head already masked, they should be near-identical.

### Measured: the general model wins

Hepatocyte blocks converted to bonus points, same folds and seed:

| Model | accuracy | rank | magnitude | **bonus** |
|---|---:|---:|---:|---:|
| `two_stage_struct_xgb` (general) | 2.089 | 1.516 | 0.00 | **3.605 / 9** |
| `two_stage_struct` (general) | 2.089 | 1.514 | 0.00 | **3.603 / 9** |
| `specialist_hepa`, rows restricted | 2.061 | 1.477 | 0.00 | 3.538 / 9 |

**Restricting rows costs 0.067 points, so the specialist is the worse answer.** Re-reading the
brief explains why it was never required: *"use only the hepatocyte reporter data — the `rel_hepa`
column — as the model's training **labels**"*, and the 88 sequences "carry no usable label". The
restriction is on labels, not sequences. Our hepatocyte head masks unlabelled rows out of every
fit already, so those 88 sequences only ever contributed k-mer, structure and kNN-neighbourhood
context — which is permitted, and which helps.

`specialist()` therefore takes `restrict_rows=False` by default, and with that setting it reduces
to the general model's hepatocyte head.

**Recommendation: ship no separate bonus artefact.** Submit the main model and let the organizers'
fallback score the bonus from its `rel_hepa` column. It is compliant, it is better by 0.067, and it
is one fewer thing to get wrong on submission day. The specialist machinery stays in the repository
as the evidence for that choice, and as a ready answer if a judge wants a standalone model.
