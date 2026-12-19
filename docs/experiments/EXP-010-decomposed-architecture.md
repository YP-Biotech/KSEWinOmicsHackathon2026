# EXP-010 — Shared-plus-residual architecture: a negative result that locates the real problem

- **Date:** 2026-12-19
- **Author:** Ivan
- **Under decision:** ADR-0006; motivates ADR-0008
- **Commands:** `python scripts/analyze_headroom.py --model decomposed`,
  `python scripts/analyze_blend.py --base two_stage_struct_xgb --other decomposed`

## Hypothesis

[EXP-008](EXP-008-headroom.md) localised block 4's shortfall to one pair — myotubes against T
cells, ρ(Δlog2) 0.514 against 0.845 and 0.886 for the hepatocyte pairs — worth **+2.89**.

The architectural argument for attacking it: write a measurement as `log2_c = s + d_c`, a shared
activity level plus a cell-specific deviation. Block 4 scores only `Δ_ab = d_a − d_b`, where `s`
cancels. Independent per-cell heads never get that cancellation — each predicts `s + d_c` as one
number, carries its own error in the shared component, and two independent errors **add** in the
difference. Predict `s` once, share it, and that error cancels by construction while the residual
heads fit the quantity block 4 actually reads.

EXP-008 had also measured the predicted symptom: our output was 48.1 % shared where the
measurements carry 29.7 %.

## Result — the architecture does not work

`src/ires/models/decomposed.py`, same folds and seed, no new raw features (EXP-009 showed extra
columns hurt trees at this sample size).

| Model | total | B1 | B2 | B3 | B4 |
|---|---:|---:|---:|---:|---:|
| `two_stage_struct_xgb` | **35.72** | 12.92 | 7.08 | 0.00 | 15.72 |
| `decomposed` | **33.11** | 12.45 | 5.04 | 0.00 | 15.62 |

**2.6 points worse.** The parts tell a more interesting story than the total:

| | `mtubes` AUPRC | `tcell` AUPRC | `hepa` AUPRC | `mtubes`/`tcell` ρ(Δ) |
|---|---:|---:|---:|---:|
| baseline | 0.4953 | 0.7735 | **0.8663** | 0.5144 |
| decomposed | **0.5315** | **0.7955** | 0.8074 | **0.5356** |

Detection improved markedly for myotubes and T cells — a well-modelled shared activity level is a
better detector — and the target pair moved in the predicted direction. But hepatocyte AUPRC fell
by 0.059, which at 0.159 points per 0.01 (EXP-008) is the single most expensive thing we could have
broken, and within-active ρ collapsed in every cell type.

**And the mechanism did not fire.** Predicted output stayed 50.8 % shared, against 48.1 % before —
the share the decomposition was built to reduce went *up*. The reason is plain in hindsight:
deviations are the harder target, so regularised residual heads shrink them toward zero, and
recombining `ŝ + d̂` leaves an output even more dominated by the shared level than before.

### Blending does not rescue it

Rank-blending the two cached models, `final = base + w·(rank(other) − ½)·sd(base)`:

| weight | 0.00 | 0.30 | 0.50 | 0.75 | 1.00 | 2.00 |
|---|---:|---:|---:|---:|---:|---:|
| total | 35.72 | 35.85 | 35.88 | **35.88** | 35.85 | 35.64 |

Best is **+0.16**, inside a fold standard deviation of about 1.0, and the weight was chosen on the
same out-of-fold predictions the score is read from. On the target pair it buys ρ(Δ) 0.5144 →
0.5329: **+0.019 where +0.37 was needed.** Not shipped.

## What the failure tells us, which is worth more than the model

**Rearranging what we have cannot close that pair, because we have no cell-type-specific inputs at
all.** Every feature in the pipeline — k-mers, handcrafted, ViennaRNA structure, circular junction,
kNN homology — is a function of the sequence alone. The same sequence presents an identical feature
vector to all three heads. The *only* thing that distinguishes the myotube head from the T-cell head
is the labels they were fitted on, and those labels correlate at **+0.744**.

So for the two cell types that behave alike, the heads are being asked to produce different answers
from identical inputs and nearly identical supervision. That is not a capacity problem, a loss-shape
problem, or an architecture problem. It is missing information, and no reorganisation of
sequence-only features will supply it.

Which points somewhere specific. An IRES is active in a cell type when the trans-acting factors it
binds are present there, so the natural cell-type-specific feature is an interaction:

> (count of the binding motif for ITAF *j* in sequence *i*) × (expression of ITAF *j* in cell type *c*)

That term differs across cell types for the same sequence **by construction** — it is the first
feature family we would have that does. And the extension dataset supplies exactly the needed side:
`counts_myotubes_GSE81965.tsv` (5 samples), `counts_cd8_tcells_GSE245739.tsv` (5), and
`counts_hepatocytes_GSE146023.tsv` (3).

ADR-0006 told everyone not to start on the extension on the grounds that it "chases block 4". Block
4 is where the largest remaining prize is, and this experiment shows it is the one place that cannot
be reached any other way. See **ADR-0008**.

## Limitations

1. One knob of this design is untested: `residual_weight > 1` would amplify the deviations against
   the shared level and directly counter the diagnosed shrinkage. Each value costs a full refit, and
   the blend sweep is a cheap proxy for the same trade — it caps out at +0.16 — so this was not
   pursued. Someone reviving the architecture should start there.
2. The blend weight carries selection bias, being chosen on the predictions it is scored on. With
   one parameter the bias is small but not zero; it is not shipped, so nothing depends on it.
3. The decomposition defines `s` as the mean over cell types a sequence was measured in, so the 88
   rows without a hepatocyte reading take their deviations against a two-cell mean. That
   inconsistency was accepted to keep the rows and is not the reason the model failed — the failure
   is visible in all three cell types, including the 1,598 with complete data.
