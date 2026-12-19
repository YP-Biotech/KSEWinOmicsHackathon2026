# EXP-004 — What the model knows beyond composition

- **Date:** 2026-12-19
- **Author:** Ivan
- **Under decision:** ADR-0002
- **Command:** `python scripts/analyze_negatives.py`

## Hypothesis

EXP-001 showed composition alone scores 33.24 / 75, which raised the worry that everything we have
is composition. If so, any external negative set that is not composition-matched would be separated
by **provenance** rather than by IRES activity — the classic failure of the published IRES
literature, and invisible to cross-validation because the shortcut generalises across folds.

Two questions: do our features see anything beyond dinucleotide composition, and has the model
learned anything IRES-specific?

## Method

A dinucleotide-preserving shuffle (Altschul & Erikson 1985) of each sequence: identical length,
identical GC, identical counts of all 16 dinucleotides, same first and last base — verified in
`tests/test_negatives.py`. Only higher-order structure differs. A plain mononucleotide shuffle is
included as a positive control; it destroys dinucleotide bias and must be easy to detect.

Each sequence and its own shuffle share a cluster id, so they always land in the same fold.

## Result 1 — the features do carry higher-order signal

Out-of-fold AUC for telling a real sequence from a shuffle of itself:

| feature group | vs dinucleotide shuffle | vs mononucleotide shuffle |
|---|---|---|
| 1–2mers (calibration check) | **0.500** | 0.930 |
| 3mers | 0.792 | 0.947 |
| 4mers | 0.824 | 0.946 |
| handcrafted | 0.722 | 0.823 |
| all | **0.850** | 0.957 |

The 1–2mer row is the check that the test is sound: the shuffle preserves those features exactly,
and the classifier scores 0.500 — chance, to three decimals. The shuffle is doing what it claims.

Against that baseline, 3-mers and above reach 0.850. **Our features are not purely composition.**

The mononucleotide column is the warning. A negative set that is not composition-matched is
separable at AUC 0.93–0.96 — trivially, on dinucleotide bias alone. That is exactly how an external
negative set would be learned, and it would look like a great result.

## Result 2 — the model is IRES-specific for two cell types, and not for the third

Predicted log2 activity of a real sequence minus that of its own shuffle, out of fold:

| cell | mean Δ, all sequences | real higher | mean Δ, **true actives** | real higher |
|---|---|---|---|---|
| mtubes | +0.220 | 63.6 % | **+0.710** | **87.9 %** |
| tcell | +0.226 | 60.2 % | **+0.825** | **91.0 %** |
| hepa | −0.007 | 46.7 % | +0.014 | 52.4 % |

For myotubes and T cells this is the result we wanted: destroy higher-order structure while holding
composition exactly fixed, and predicted activity falls for roughly nine in ten genuine actives, by
0.7–0.8 in log2. The model has learned something about those sequences that is **not** their base
composition.

For hepatocytes it has learned nothing of the kind — the shuffle changes the prediction by 0.014,
which is indistinguishable from nothing. Whatever drives the hepatocyte head, it survives having the
sequence rearranged. Given that hepatocytes are 56 % active and anti-correlated with the other two,
the plausible reading is that the hepa head is reading composition and length, and that "active in
hepatocytes" is a much weaker, less structural property than "active in myotubes".

## Verdict

ADR-0002 is decidable. Train on MPRA inactives; keep shuffles as diagnostics, not training data.
The shortcut risk from external negatives is now quantified rather than asserted: 0.93–0.96.

The hepatocyte finding is the more interesting one and was not what we went looking for. It is a
limitation to state in the presentation, and it says that structure-aware features — the planned
route to blocks 2 and 3 — should be expected to help myotubes and T cells and to do nothing for
hepatocytes.

## What to try next

1. **Re-run result 2 after any structure feature lands.** If the hepa delta stays at zero while the
   other two grow, that is strong evidence the hepa head needs a different feature family entirely,
   and it is cheap to check.
2. **Do not train on real-vs-shuffled as an auxiliary task** without measuring it end to end: at
   AUC 0.850 it is a learnable task, but it optimises "looks unshuffled", not "is an IRES".
3. If anyone pulls IRESite or Rfam positives, the source-shuffle control in ADR-0002 is mandatory
   before the data enters training, and this script is the template for it.
