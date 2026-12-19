# ADR-0005 — Homology transfer, and separate heads per cell type

- **Status:** proposed
- **Date:** 2026-12-19
- **Owner:** — (unclaimed)
- **Affects:** `src/ires/features/kmers.py`, `src/ires/models/`

## Context

Two findings from EXP-002 point at the same structural choice, and both are measured.

**Homology carries a lot of the signal.** `approx_organism` alone explains R² = 0.70 / 0.67 / 0.27
of activity in mtubes / tcell / hepa. It is not in the submission template, so at inference we only
have the sequence — which makes recovering the nearest known relative a feature-engineering problem,
not a lookup. The current stand-in is a weighted 5-mer-profile kNN on cosine similarity. On myotubes
it is the single best component: within-active ρ of 0.285 from kNN alone against 0.179 from the
learned stage-2 model, because the 207 myotube actives are near-identical enteroviruses and
homology beats learning on that set.

**The cell types do not share a level.** Measured on the training set: mtubes and tcell correlate
at Spearman **+0.744**, but hepa is *anti*-correlated with both, at **−0.357** and **−0.378**. A
shared output level across all three would have to be wrong for one group or the other.

There is also a sampling artefact worth knowing: the **88 rows with no hepa measurement** are 86
Picornaviridae, longer than average (767 vs 597 nt), and **61.4 % active in myotubes against 9.6 %
for everything else**. They are among the strongest sequences we have. They must be dropped from the
hepa head only — dropping those rows globally would throw away the best myotube training data.

## Options

| Option | For | Against |
|---|---|---|
| A. Keep the 5-mer kNN as is | no new dependency, works offline, already measured | a crude proxy for homology |
| B. Replace with MMseqs2 or BLAST against a bundled training DB | real homology search, much better neighbours | external binary, bundled DB, offline-inference risk |
| C. Keep kNN, add alignment-to-family-consensus features | attacks within-active ranking, which is where the points are | needs family assignment, which is itself inferred |

## Decision

*To be decided.* Recommendation: **A now, C next, B only if inference stays genuinely offline.**

Option B is the obvious upgrade and Andris flagged it, but it trades a pure-Python pipeline for a
bundled binary and database. Before anyone takes that on, measure what a real homology search is
worth on myotubes specifically — that is the only cell type where the kNN component currently earns
its place (tuned `kw` is 0.5 for mtubes and 0.0 for both others).

Separate heads per cell type are **not** optional given the anti-correlation. Any future shared
encoder must keep per-cell-type output heads.

## Consequences

- Inference stays offline and pure-Python under option A, which is what the deliverable needs.
- The hepa head trains on 1,598 rows, the other two on 1,686. That asymmetry is deliberate and must
  not be "fixed" by dropping the 88 rows everywhere.
- The kNN is fold-safe as implemented: `knn_loo` excludes self when building the training feature,
  and test rows only ever see training-fold neighbours. One refinement worth testing: it excludes
  *self* but not *cluster-mates*, so inside a training fold a near-duplicate can be its own
  neighbour. That makes the training feature stronger than the test feature, which costs accuracy
  rather than leaking — but it is worth excluding the whole cluster and re-measuring.

## How we will know if this was wrong

If a real homology search does not beat the 5-mer kNN on myotubes within-active ρ, option B is not
worth its packaging cost. If excluding cluster-mates in `knn_loo` does not change the score, the
distribution shift was not material.
