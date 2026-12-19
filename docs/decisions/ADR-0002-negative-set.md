# ADR-0002 — Negative set strategy

- **Status:** accepted
- **Date:** 2026-12-19 (decided on EXP-004)
- **Owner:** Ivan
- **Affects:** `src/ires/external/`, the warm-up deliverable

## Context

The task says the negative set is "part of the solution, built by the team according to their
pre-defined and defensible logic", and the warm-up asks for a written paragraph on it. So this is
assessed on its reasoning, not only on what it does to the score.

The complication: the MPRA training set already contains its own negatives — 87.7 % of sequences
are inactive in myotubes, 82.2 % in T cells, 44.0 % in hepatocytes, and they are measured on the
same assay with the same reference. Any negatives we add from elsewhere come from a different
distribution, and a model can learn to separate *our sources* instead of IRES activity. That failure
is invisible in cross-validation if positives and negatives come from different places, because the
shortcut generalises perfectly across folds. It then collapses on the organizers' benchmark, which
is MPRA-only.

This is the classic trap of the published IRES literature: a classifier trained on IRESite
positives against random genomic negatives reports high AUC and has learned GC content.

## Options

| Option | For | Against |
|---|---|---|
| A. MPRA inactives only; add no external negatives | identical distribution to the benchmark; no shortcut | fewer sequences; no extra diversity; the warm-up asks for a strategy |
| B. Dinucleotide-shuffled positives | controls length and composition by construction; standard in RNA-structure work | destroys structure, so the model may only learn "is it shuffled" |
| C. Length-matched coding-sequence / 3′ UTR fragments | real sequence, biologically meaningful "not an IRES" | source confound; needs careful matching |
| D. Rfam families with no translation role, length-matched | structured but not IRES — attacks the "structure = IRES" shortcut directly | small; annotation-dependent |
| E. B + C + D as a labelled multi-source negative set, with source held out of the features | diversity and an explicit confound check | most work; needs a source-shuffle control |

## Decision

**Option A for training, option B as a measured diagnostic.** Decided on
[EXP-004](../experiments/EXP-004-negative-set-controls.md).

**Train on the MPRA inactives only.** They are the only negatives drawn from the benchmark's own
distribution, and all four scored blocks are computed on MPRA sequences.

**Do not add external negatives unless they are composition-matched by construction.** The shortcut
risk is no longer a worry to be argued about — it is measured. A negative set that is not
composition-matched (a plain mononucleotide shuffle stands in for one) is separable from real
sequence at **AUC 0.93–0.96** on dinucleotide bias alone. Any model trained against such a set
would learn provenance and would look excellent doing it.

**Keep the dinucleotide-preserving shuffle as a diagnostic**, in `src/ires/external/negatives.py`.
It holds length, GC and all 16 dinucleotide counts exactly fixed, so only higher-order structure
differs. `scripts/analyze_negatives.py` runs it, and the 1–2mer row of its output is the
self-check: it must come out at 0.500, and it does.

If anyone does pull IRESite or Rfam positives, the **source-shuffle control is mandatory before
that data enters training**: permute the source labels and confirm the score collapses. If it does
not, the model is reading provenance. `analyze_negatives.py` is the template.

## Consequences

- The warm-up table ([docs/warmup.md](../warmup.md), generated) lists MPRA negatives as the
  training set and the shuffled set separately as a control. Stated plainly, with the measurement
  behind it, rather than looking like we skipped the external sources.
- **Our features are not purely composition**, which was the open worry from EXP-001: against a
  dinucleotide shuffle they separate at AUC 0.850, driven by 3-mers and above (1–2mers: 0.500).
- **The model is IRES-specific for myotubes and T cells and not for hepatocytes.** Shuffling a true
  active drops its predicted activity by 0.71 and 0.83 log2 respectively, for ~90 % of them — but
  by 0.014 for hepatocytes, which is nothing. The hepatocyte head is reading composition. Expect
  structure features to help two cell types out of three, and say so in the presentation.
- External positives (IRESite, Rfam, published MPRA) remain unsourced. They are a separate question
  carrying the same confound in the opposite direction, and the same control applies.

## How we will know if this was wrong

If someone composition-matches an external negative set properly and it raises out-of-fold AUPRC
with the source-shuffle control staying flat, reopen this — option A was then too conservative.
Re-run `scripts/analyze_negatives.py` after any new feature family lands: if the hepatocyte delta
is still zero while myotubes and T cells grow, the hepa head needs a different feature family and
that is a decision of its own.
