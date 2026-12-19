# ADR-0007 — Reopen ADR-0005: learned Stage 2 beats 5-mer kNN on myotubes

- **Status:** accepted
- **Date:** 2026-12-19
- **Owner:** Marko
- **Affects:** `ADR-0005`, `src/ires/models/structure_specialists.py`

## Context

[ADR-0005](ADR-0005-homology-and-cell-type-heads.md) explicitly set a numeric reopen trigger:

> *"Reopen this if a learned feature beats **0.263** on myotube within-active ρ — at that point the kNN component has no remaining job and `kw` should fall to 0 there too."*

In [EXP-005](../experiments/EXP-005-vienna-structure.md) (same 5-fold cluster-grouped CV, `SEED = 20260101`, `ires.scoring.score`), learned Stage 2 models beat `0.263` on myotubes:

| Model (myotubes actives, `n=207`) | Within-active Spearman `ρ` |
|---|---:|
| `knn_k5` (ADR-0005 baseline) | `0.2628` |
| `hgb_kmer` (Andrii's Stage 2) | `0.2316` |
| `et_ks` (ExtraTrees on k-mers + structure) | **`0.2721`** |
| `lgbm_kmer` (LightGBM on k-mers) | **`0.2880`** |
| `mtubes` specialist ensemble (`lgbm_kmer + et_ks + knn_k5`) | **`0.3070`** |

## Options

| Option | For | Against |
|---|---|---|
| A. Keep ADR-0005 unchanged (keep `kw > 0`, defer MMseqs2/BLAST) | zero code churn | contradicts the measured trigger |
| B. Drop `knn_k5` from Stage 2 (`kw = 0` everywhere); keep MMseqs2/BLAST deferred | cleaner pure-learned Stage 2 | may lose slight diversity benefit if `knn` helps in ensemble |
| C. Keep `knn_k5` as one equal member inside a tree+kNN ensemble while keeping MMseqs2/BLAST deferred | preserves the `0.3070` myotube ensemble; no external binary | keeps a small kNN reference matrix at inference |

## Decision

**Option C.** Reviewed by Ivan 2026-12-19 and accepted as proposed: the condition Marko attached
to it was met in the same experiment. Nested inner-fold selection kept `knn_k5` for myotubes in
4 of 5 folds, so it is still earning its place in the ensemble rather than being carried by the
outer-fold view. The nested audit also bounds the damage if this is wrong — `35.58` nested
against `35.77` fixed is `-0.19`, and a zero-selection all-8 average still scores `35.25`.

What **does not** change from ADR-0005:
- **MMseqs2 / BLAST stays deferred** (homology drives detection, not within-active ranking — EXP-003).
- **Separate heads per cell type remain mandatory** (`hepa` anti-correlates with `mtubes`/`tcell`).
- **88 rows missing `hepa` remain dropped from the `hepa` head only.**

## Consequences

- `two_stage_struct` does **not** need MMseqs2/BLAST packaging.
- Under `ADR-0006`, further homology work stays deprioritized behind banking a submission, the presentation (15 pts), and the bonus specialist (9 pts).

## How we will know if this was wrong

If dropping `knn_k5` strictly improves the nested Stage-2 selection CV score on `mtubes`, switch to Option B (`kw = 0` everywhere).
