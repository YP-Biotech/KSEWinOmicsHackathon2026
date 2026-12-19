# ADR-0002 — Negative set strategy

- **Status:** proposed
- **Date:** 2026-12-19
- **Owner:** — (unclaimed — this one needs a person)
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

*To be decided.* Recommendation to the team, for discussion:

Use **A as the scored training signal** — the MPRA inactives are the only negatives drawn from the
benchmark's own distribution, and blocks 1–4 are all computed on MPRA sequences.

Use **B and D as a diagnostic**, not as training data: build them, measure whether a model
separates positives from them, and report that in the warm-up as evidence about *what the model has
learned*. If our model cannot tell a real IRES from a dinucleotide shuffle of itself, it is reading
composition, not structure. That is a finding worth presenting under block 5.

Whoever takes this must also run the **source-shuffle control**: train with source labels permuted
and confirm the score collapses. If it does not, the model is reading provenance.

## Consequences

- The warm-up composition table will show MPRA-derived negatives as the training set, with
  shuffled and structured-non-IRES sets listed separately as controls. That needs to be stated
  plainly rather than looking like we skipped the task.
- External positives (IRESite, Rfam, published MPRA) are a separate question from negatives and
  carry the same source-confound risk in the opposite direction. They are not covered here.

## How we will know if this was wrong

If adding external negatives raises out-of-fold AUPRC but the source-shuffle control also scores
well, we have learned provenance and must drop them. If the model cannot distinguish positives
from their own dinucleotide shuffles, no amount of negative-set engineering will fix block 1 — the
features are the problem.
