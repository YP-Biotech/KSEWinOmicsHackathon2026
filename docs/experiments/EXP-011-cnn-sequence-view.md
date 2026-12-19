# EXP-011 — 1D dilated CNN over one-hot sequence: the positional view carries nothing we can use

- **Date:** 2026-12-19
- **Author:** Andris
- **Commit:** branch `claude/neural-sequence-view`, merged to main 2026-12-19
- **Under decision:** ADR-0009
- **Command:** `python scripts/train_neural.py --seeds 1 --epochs 40`
  (not `run_cv.py` — the model is not registered in `scripts/predict.py:MODELS`, which is Ivan's
  file. Same `ires.validation.cross_validate` and `ires.scoring.score` path, same seeded folds, so
  the number is directly comparable; it is just not on the leaderboard yet.)

## Hypothesis

k-mer counts discard position, so a convolution over one-hot bases should reach signal the tabular
feature matrix cannot represent — specifically the myotube length band (`618–820 nt` against
`327–949` overall) — and raise myotube within-active ρ above `0.30`.

## Setup

New `src/ires/models/neural.py`. Dilated 1D CNN: strided stem, three residual dilated blocks
(dilations 1/2/4) with max-pool downsampling, attention pooling, and sequence length concatenated
explicitly before the heads (global pooling discards it, and length is the clue being chased).
143,860 parameters. Three output units on a **shared trunk**. Targets standardised per cell type
inside each training fold; the 88 rows missing `hepa` masked out of that head only; actives
weighted ×2 in the loss because blocks 2 and 3 score them only. Early stopping on a 15 %
cluster-grouped split of the training fold, patience 8. CPU, 2 threads, one seed.

## Result

| Block | Points | Previous (`two_stage_struct_xgb`) |
|---|---|---|
| Accuracy | 8.70 / 21 | 12.92 |
| Rank | 1.68 / 18 | 7.08 |
| Magnitude | 0.00 / 15 | 0.00 |
| Discrimination | 9.91 / 21 | 15.72 |
| **Total** | **20.29 / 75** | **35.72** |

Per-fold totals: 20.99, 23.28, 22.57, 21.08, 21.35 (mean 21.85, sd 0.91).

Within-active ρ, the quantity ADR-0009 pre-registered on:

| cell | CNN | tabular | pre-registered bar |
|---|---|---|---|
| mtubes | **0.045** | 0.185 | 0.30 |
| tcell | 0.204 | 0.493 | — |
| hepa | **0.032** | 0.509 | — |

AUPRC also fell everywhere: 0.465 / 0.702 / 0.655 against 0.503 / 0.777 / 0.868.

## Verdict

**Refuted, decisively.** It misses the pre-registered bar by a factor of seven on myotubes, and
loses 15.4 points overall — worse than the composition-only baseline (33.24). It does not go on the
leaderboard as a candidate and it does not join the stage-2 pool.

Two honest caveats on *what exactly* was refuted:

1. **The trunk is shared, which ADR-0005 forbids for a reason.** Everything up to the final linear
   layer is common to all three cell types, and `hepa` anti-correlates with the other two
   (spearman −0.36 / −0.38). `hepa` ρ collapsing from 0.509 to 0.032 is exactly the symptom that
   decision predicts. So this run confounds "convolutional view" with "shared trunk", and the
   second is the more likely culprit for the hepatocyte number.
2. **It may be underfit.** The run took 4.3 minutes, not the projected 16: early stopping fired
   around epoch 11 of 40 on every fold. A 15 % grouped validation split of ~1,365 rows is a noisy
   stopping signal.

Neither caveat rescues the headline. Even granting both, the gap to close on myotubes is 0.045 →
0.30, and the tabular models already reach 0.185 on features that cost seconds to compute.

## What to try next

**Nothing on this line.** Three separate per-cell CNNs with longer patience would settle caveat 1
cleanly, but it triples the cost to resolve a confound that cannot plausibly move ρ by the required
margin, and ADR-0006 puts myotube structure features and the presentation ahead of it.

If anyone wants the positional information without the dependency, ADR-0009 option D is the cheap
version: positional k-mer counts (sequence split into bins, k-mers counted per bin) plus
band-relative length features, fed to the existing stage 1. No `torch`, no submission risk, and it
encodes the same clue the CNN was built to learn. That is a feature-engineering task in
`src/ires/features/`, so it belongs to Andrii and Marko, not to a new model file.

**For the presentation:** this is a measured negative on the last untried information source, which
is the kind of result the brief explicitly rewards. The one-line version is that sequence position
and length, learned end to end from 1,686 sequences, carry less usable signal than counting k-mers
— and that the data, not the model class, is the binding constraint.

## Review (Ivan, 2026-12-19) — and the finding buried in it

Verdict accepted; the pre-registered rule fired and was honoured. Corrected the comparison column,
which had block 4's `15.72` sitting in the accuracy row and carried `35.87` for the baseline — that
figure predates the silent-fallback fix and the verified total is `35.72` (B1 12.92, B2 7.08, B3
0.00, B4 15.72). The verdict is untouched either way.

The caveat handling is right: both confounds are named, and both are correctly judged too small to
close a sevenfold gap. Shared-trunk-versus-convolutional-view genuinely is confounded here, and the
hepatocyte collapse from 0.509 to 0.032 is exactly what ADR-0005 predicts, so the honest claim is
the narrower one you made rather than "CNNs do not work".

**The more valuable result is in EXP-012 and deserves to be stated here too.** Myotube within-active
ρ is 0.185, and I verified that **sequence length alone gives 0.1667** (n=207, p=0.016). So the CNN
was asked to learn, from 1,365 sequences, a signal the tabular model barely has — and nearly all of
what it does have is one number you can compute with `len()`.

I measured the same thing in the other two cell types, which sharpens it into a three-way split:

| cell | ρ from length alone | model ρ | reading |
|---|---|---|---|
| mtubes | **+0.167** (p=0.016) | 0.186 | essentially *all* of it is length |
| tcell | **+0.360** (p=1.3e-10) | 0.489 | most of the way there on length alone |
| hepa | **−0.042** (p=0.21) | 0.506 | nothing — this one is genuinely modelled |

That reframes the myotube problem. It is not that our features are too weak to rank myotube actives;
it is that nothing in the sequence beyond its length appears to predict myotube IRES strength at
all. Worth saying in the presentation, and it independently supports both this record's verdict and
[ADR-0010](../decisions/ADR-0010-block4-pins-the-value-scale.md).
