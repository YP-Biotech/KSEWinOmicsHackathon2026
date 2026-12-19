# ADR-0004 — Calibration: one global scale, never per cell type

- **Status:** accepted
- **Date:** 2026-12-19
- **Owner:** Andris
- **Affects:** `src/ires/models/two_stage.py`, anything that post-processes predictions

## Context

Blocks 1, 2 and 4 are rank-based, so they are invariant to any monotone rescaling of the
predictions. Block 3 is not: it is an RMSE in log2 units, so it depends on the absolute spread.
That makes post-hoc rescaling look like free points — shrink the predictions towards `κ` and block 3
improves while nothing else can change.

That reasoning is correct only for a **single global** scale. It breaks for a per-cell-type one.
Block 4 scores the Spearman correlation of *differences between cell types*. Scale each cell type by
a different factor and the predicted differences are no longer a monotone function of the original
ones, so block 4 moves — downwards.

## Decision

Apply **one global scale and a per-cell shift to `κ`**:

```python
calibrate(pred, kappa, scale) -> {c: kappa[c] + scale * (pred[c] - mean(pred[c]))}
```

The shift is per cell type and is harmless, because a constant offset cancels in the differences
within a cell-type pair. The **scale** is shared. Do not fit a per-cell-type slope.

`calibrate_to_benchmark()` in `src/ires/models/two_stage.py` implements the per-cell-type version,
with the shrinkage derivation, and is deliberately **not** called by the prediction path. It is kept
as evidence, not as an option.

## Consequences

Measured twice, both times a net loss:

| Variant | Block 4 | Gain on block 3 | Net |
|---|---|---|---|
| Oracle per-cell affine (his folds) | 15.63 → 11.04 | ≤ 0.6 | **−4.0** |
| Shrinkage-optimal per-cell scale (his folds) | 15.42 → 13.85 | ≤ 1.0 | **−0.6** |
| Shrinkage-optimal per-cell scale (our seeded folds) | 15.25 → 12.97 | ≤ 1.0 | **−1.3** |

Reproduced with `scripts/analyze_calibration.py`: the per-cell scales come out at 0.074 / 0.216 /
0.364 — a nearly fivefold spread between myotubes and hepatocytes, which is exactly why the
predicted differences stop being monotone. The effect is larger on our folds than on his, so the
conclusion holds with room to spare.

The chosen global scale is `0.20`, picked against the fold-recomputed `R_hi` (see ADR-0001 on why
the published constant cannot guide this). Andris's note that we should shrink *further* than the
CV optimum is well founded: the benchmark actives are tighter than ours, so a spread calibrated on
training will be too wide at test time.

Accepting this costs us at most about 1 point of block 3 that a per-cell scheme could reach, in
exchange for not losing 1.6 of block 4. It is the right trade at today's accuracy, and it stops
being the right trade only if block 3 becomes reachable — which needs within-active ρ around
0.6–0.7, far above today's 0.22–0.48.

## How we will know if this was wrong

If within-active ρ rises past ~0.6, re-measure: at that point block 3 is worth real points and the
balance may flip. Re-run the comparison in `scripts/analyze_calibration.py` rather than assuming.
