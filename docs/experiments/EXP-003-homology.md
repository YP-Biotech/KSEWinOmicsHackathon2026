# EXP-003 — What homology is actually worth

- **Date:** 2026-12-19
- **Author:** Ivan
- **Under decision:** ADR-0005
- **Commands:** `python scripts/run_cv.py --model two_stage_cw` · `python scripts/analyze_homology.py`

## Hypothesis

Two questions ADR-0005 could not be decided without.

1. The training kNN feature excludes self but not cluster-mates, so it should be stronger at train
   time than at test time. Fixing that should help.
2. The task is metagenomic screening, where candidates have no close relative. If accuracy depends
   on having one, that is our headline limitation and it bounds what a real homology search buys.

## Result 1 — excluding cluster-mates changes nothing

| model | out-of-fold | per-fold sd |
|---|---|---|
| `two_stage` (excludes self only) | 34.10 | 1.03 |
| `two_stage_cw` (excludes the whole cluster) | **34.16** | 1.34 |

A difference of +0.06 against a fold spread of ~1.0. **No effect.** The asymmetry is real — the
neighbour sets demonstrably differ — but 1,446 of 1,522 clusters are singletons, so for 86 % of
rows there is no cluster-mate to exclude in the first place.

Sub-question closed. `two_stage_cw` stays registered as the more defensible variant, but this is
not where points are.

## Result 2 — homology drives *detection*, not ranking

Out-of-fold rows binned by top cosine similarity of their 5-mer profile to their training fold.

**Active fraction by similarity band** — this is the striking one:

| nearest-neighbour similarity | n | mtubes | tcell | hepa |
|---|---|---|---|---|
| < 0.80 | 1376 | 0.062 | 0.081 | 0.588 |
| 0.80 – 0.90 | 303 | **0.399** | **0.620** | 0.406 |
| 0.90 – 0.95 | 7 | 0.143 | 0.143 | 0.571 |

Having a close relative raises the myotube active rate from 6 % to 40 %, and the T-cell rate from
8 % to 62 %. Similarity *is* a detection feature, which is why the kNN input helps stage 1. Note
hepatocytes move the other way — consistent with the anti-correlation in ADR-0005.

**Within-active ρ by the same bands** — no such effect:

| nearest-neighbour similarity | mtubes | tcell | hepa |
|---|---|---|---|
| < 0.80 | −0.065 | 0.376 | 0.462 |
| 0.80 – 0.90 | −0.029 | 0.159 | 0.435 |

Ranking among actives does **not** improve when a relative is available; for T cells it is clearly
worse. Two consequences:

- **Good news for the application.** Performance does not collapse on novel sequences. 1,376 of
  1,686 rows sit below 0.80 similarity, so our grouped CV already measures mostly the
  metagenomic-screening regime. That is worth saying in the presentation rather than conceding it
  as a limitation.
- **Stage 1 cannot rank myotube actives at all** (ρ ≈ −0.07 and −0.03, i.e. nothing, in both
  bands). The 207 myotube actives are a near-identical group; detecting them is easy and ordering
  them is untouched. That is where block 2's missing points are.

## Result 3 — the kNN wins only on myotubes, and by less than reported

Within-active ρ of each stage-2 component alone, our seeded folds:

| cell | n actives | kNN among actives | stage-2 GBM | EXP-002 reported |
|---|---|---|---|---|
| mtubes | 207 | **0.263** | 0.230 | 0.285 vs 0.179 |
| tcell | 300 | 0.201 | **0.529** | 0.201 vs 0.505 |
| hepa | 895 | 0.181 | **0.538** | 0.181 vs 0.519 |

The direction holds — the kNN beats the learned model on myotubes and loses badly elsewhere, which
is exactly what the tuned weights say (`kw` 0.5 / 0.0 / 0.0). But the myotube margin is **0.263
against 0.230, not 0.285 against 0.179**. On our folds the learned model is nearly as good as
homology there. The case for a real homology search is therefore weaker than EXP-002 implies.

## Verdict

ADR-0005's recommendation changes. A real homology search (MMseqs2/BLAST) would mostly improve
**detection** in myotubes and T cells — block 1, where 8.5 points remain — and barely touch
within-active ranking, where 24 points remain. It is not the highest-value work, and it costs a
bundled binary and database against an offline-inference requirement.

Separate heads per cell type remain mandatory, unaffected by any of this.

## What to try next

1. **Myotube within-active ranking is the clearest gap in the model** — stage 1 has literally no
   ordering signal there, and homology only matches it. Anything structural (alignment to an
   enterovirus consensus, positional mismatch counts against it) is attacking an untouched problem.
2. Do **not** start on MMseqs2 until something beats 0.263 on myotube within-active ρ by a learned
   route. If nothing does, homology is the only lever there and the packaging cost becomes worth it.
3. The 0.90+ similarity bands are empty by construction — grouped folds remove near-duplicates.
   We cannot measure the high-homology regime locally, and the benchmark may contain it.
