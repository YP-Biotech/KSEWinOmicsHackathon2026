# ADR-0005 — Homology transfer, and separate heads per cell type

- **Status:** accepted
- **Date:** 2026-12-19 (decided on EXP-003)
- **Owner:** Ivan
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

**Option A — keep the 5-mer kNN. Option B is explicitly deferred, and C is where the work goes.**

The measurement that decided it is [EXP-003](../experiments/EXP-003-homology.md): homology drives
**detection**, not within-active ranking.

Having a close relative in the training set raises the myotube active rate from 6 % to 40 % and the
T-cell rate from 8 % to 62 % — similarity is a strong detection feature, which is why the kNN input
helps stage 1. But within-active ρ does *not* improve with similarity (myotubes −0.065 below 0.80
against −0.029 above; T cells 0.376 against 0.159, i.e. worse). So a better homology search buys
block 1, where 8.5 points remain, and not blocks 2 and 3, where 24 do.

The kNN's advantage is also narrower than EXP-002 reported. On our seeded folds the myotube
within-active ρ is **0.263 for the kNN against 0.230 for the learned stage-2 model**, not 0.285
against 0.179. The learned route is nearly as good there already.

**Nobody starts on MMseqs2 or BLAST until a learned feature beats 0.263 on myotube within-active ρ.**
If none does, homology is the only lever on that cell type and the packaging cost becomes
justified; that is the trigger to reopen this.

Separate heads per cell type are **not** optional given the anti-correlation. Any future shared
encoder must keep per-cell-type output heads.

## Consequences

- Inference stays offline and pure-Python under option A, which is what the deliverable needs.
- The hepa head trains on 1,598 rows, the other two on 1,686. That asymmetry is deliberate and must
  not be "fixed" by dropping the 88 rows everywhere.
- The kNN is fold-safe as implemented: `knn_loo` excludes self when building the training feature,
  and test rows only ever see training-fold neighbours.
- The cluster-mate asymmetry flagged in the first draft of this record was **measured and does not
  matter**: 34.16 against 34.10, well inside a fold spread of ~1.0, because 1,446 of 1,522 clusters
  are singletons and most rows have no cluster-mate to hide. `knn_loo` now takes a `groups`
  argument and `--model two_stage_cw` uses it, as the more defensible default, but it buys nothing.
- **Our CV already measures the screening regime.** 1,376 of 1,686 rows sit below 0.80 similarity
  to their training fold, and accuracy there is as good as in the high-similarity band. Performance
  does not depend on having a close relative, which is the opposite of the limitation we expected
  and belongs in the presentation as a strength.
- We **cannot** measure the high-homology regime locally: grouped folds leave only 7 rows above
  0.90 similarity and none above 0.95. If the organizers' benchmark contains near-duplicates of
  training sequences, our estimate is conservative there.

## How we will know if this was wrong

Reopen this if a learned feature beats 0.263 on myotube within-active ρ — at that point the kNN
component has no remaining job and `kw` should fall to 0 there too. Reopen it the other way if
block 1 becomes the binding constraint, since that is the block a real homology search would move.
