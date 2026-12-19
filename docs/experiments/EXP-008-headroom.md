# EXP-008 — Where the remaining points actually are

- **Date:** 2026-12-19
- **Author:** Ivan
- **Under decision:** ADR-0006
- **Commands:** `python scripts/analyze_headroom.py --model two_stage_struct_xgb`,
  `python scripts/analyze_isotonic.py --model two_stage_struct_xgb`

## Hypothesis

The per-block totals say where we stand, not what a unit of work is worth. Three questions they
cannot answer: which of block 4's three pairs drags its single mean correlation, whether a point of
AUPRC is worth the same in every cell type, and how much of a predicted log2 is shared across cell
types rather than specific to one — since only the specific part can score block 4.

## Result

Out of fold, `two_stage_struct_xgb`, 5-fold cluster-grouped, `SEED = 20260101`. Predictions cached
in `work/oof_two_stage_struct_xgb.csv` so later analyses need no refit.

### 1. Block 4's gap is one pair, and it is worth 2.89 points

| Pair | ρ of Δlog2 |
|---|---:|
| `mtubes` / `tcell` | **0.5144** |
| `mtubes` / `hepa` | 0.8447 |
| `tcell` / `hepa` | 0.8862 |

Mean 0.7484 → 15.72 / 21. **If the myotube/T-cell pair reached what the T-cell/hepatocyte pair
already manages, block 4 would be 18.61 / 21 — a gain of +2.89, the largest single reachable number
left in the automatic blocks.**

It also has a clean explanation. Myotubes and T cells correlate at **+0.744** in the measurements,
so their difference is small and noise-dominated; hepatocytes anti-correlate with both (−0.357,
−0.378), so those differences are large and easy. We are not failing at cell-type discrimination in
general — we are failing to separate the two cell types that behave alike.

### 2. A point of hepatocyte AUPRC is worth twice a point of myotube AUPRC

Block 1 is `7·(AUPRC − π)/(1 − π)`, and `π` ranges from 0.12 to 0.56, so the `1/(1 − π)` factor
differs sharply:

| Cell | π | AUPRC | points per +0.01 AUPRC |
|---|---:|---:|---:|
| `mtubes` | 0.1228 | 0.4953 | 0.0798 |
| `tcell` | 0.1779 | 0.7735 | 0.0852 |
| `hepa` | **0.5601** | 0.8663 | **0.1591** |

Hepatocytes were already the bonus cell type. They are also the cheapest block-1 points. Every unit
of hepatocyte detection work is paid for twice.

### 3. We spend half our capacity on the component that cannot score block 4

Decomposing log2 into a row-mean shared part and a cell-specific residual, over sequences measured
in all three cell types:

| | shared | cell-specific |
|---|---:|---:|
| measured | 29.7 % | **70.3 %** |
| predicted | **48.1 %** | 51.9 % |

The biology is mostly cell-specific and our predictions are half generic. Block 4 scores only the
specific part, so capacity spent on the shared component is capacity block 4 never sees. (Our ρ on
the specific component is already 0.724 / 0.833 / 0.889, so the component itself is well modelled —
the problem is its share of the output.)

### 4. Block 3 is worth 0.14 points, not the 1.9 projected

The sweep nobody had run. Shrinking all predictions toward κ by a global factor — exactly invariant
for blocks 1, 2 and 4, so it is free:

| factor | 1.00 | 0.50 | 0.25 | 0.10 | ceiling |
|---|---:|---:|---:|---:|---:|
| `mtubes` RMSE | 1.1279 | 0.7940 | 0.6912 | 0.6634 | 0.4911 |
| `tcell` RMSE | 1.2308 | 0.8731 | 0.7768 | 0.7600 | 0.6976 |
| `hepa` RMSE | 0.4013 | 0.4092 | 0.4198 | 0.4282 | 0.3858 |

**No factor crosses any ceiling**, and hepatocytes get worse as you shrink. Block 3 stays 0.00 and
the best factor is 1.00 — the shipped calibration.

What does buy something is the **intercept**, which pure shrinking never touches. A per-cell
intercept with the scale left alone is also free for block 4 (a constant offset per cell shifts
Δlog2 by a constant and cannot change its ranking):

| variant | B1 | B2 | B3 | B4 | total |
|---|---:|---:|---:|---:|---:|
| as shipped | 12.92 | 7.08 | 0.00 | 15.72 | **35.72** |
| per-cell intercept, scale 1 | 12.86 | 6.94 | **0.14** | 15.65 | 35.59 |
| per-cell intercept **and** scale | 12.84 | 6.79 | 0.10 | **13.31** | 33.03 |

The intercept gets T cells to RMSE 0.6819 against a ceiling of 0.6976 — block 3 scores for the first
time. The measured total still falls, but only because the intercept was fitted *per fold* here, and
fold-to-fold differences shuffle ranks across fold boundaries. At submission time one intercept is
fitted on all 1,686 rows and applied as a single constant, where the invariance is exact, so the
deployed version is **+0.14 and nothing else moves**. Per-cell *scales* confirm ADR-0004 by costing
2.41 on block 4.

Isotonic recalibration was also tried and is the wrong tool: it scores −8.03 overall, because its
plateaus tie predictions together and destroy the rank resolution blocks 1, 2 and 4 all depend on.

## What this means for effort

| Target | Available | Cost |
|---|---:|---|
| Presentation | **15.00** | writing only |
| Block 4, myotube/T-cell pair | **+2.89** | hard, and now precisely located |
| Block 1, hepatocyte AUPRC | +0.16 per +0.01 | moderate, double-paid via the bonus |
| Block 2, ρ | +0.6 per +0.1 per cell | hard |
| Block 3, per-cell intercept | **+0.14** | free, one constant |

## Limitations

1. The block-4 figure assumes the myotube/T-cell pair can reach 0.886. Nothing here shows it can;
   it shows what it is worth if it does.
2. All of this is measured on training actives, whose spread **exceeds** the published `R_hi`
   (0.661 / 0.768 / 0.435 against 0.491 / 0.698 / 0.386). The benchmark's actives are tighter, so
   block-3 behaviour there may differ from the 0.14 measured here.
3. Censoring was checked and is not a factor: exactly one active sits at the floor in each cell type
   and there are no meaningful ties, so the warm-up's left-censoring affects inactives only. That
   retires "model the censoring" before anyone starts it.
