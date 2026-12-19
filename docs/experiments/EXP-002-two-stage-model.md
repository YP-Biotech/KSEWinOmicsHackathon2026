# EXP-002 — Two-stage model with homology transfer

- **Date:** 2026-12-19
- **Author:** Andris (integrated and independently re-run by Ivan)
- **Under decision:** ADR-0003 (now accepted), ADR-0004, ADR-0005
- **Command:** `python scripts/run_cv.py --model two_stage`

## Hypothesis

Blocks 2 and 3 are scored only on true actives, so a second stage fitted only on actives should
raise block 2 where a single all-rows regressor cannot (the failure measured in EXP-001).

## Setup

Per cell type, two stages blended through a logistic gate:

```
stage 1  HistGBM on ALL rows + leave-one-out kNN feature      -> detection (block 1)
stage 2  HistGBM on ACTIVE rows + kNN among actives           -> magnitude (blocks 2, 3)
final    p1 + alpha_c * sigmoid((p1 - q_c)/w_c) * (p2 - centre)
```

Features: length, log length, GC, pyrimidine fraction, longest homopolymer runs, `ATG`/`TTT`/`CCC`
density, longest non-purine stretch, plus 1–4-mer frequencies; 5-mer cosine profiles for the kNN.
`alpha`, `q`, `w` and the stage-2 mix weight are tuned per cell type by coordinate ascent on the
composite score. Global scale-and-shift calibration afterwards (ADR-0004).

## Result

His sweep, 5-fold `GroupKFold` on `cluster` (unseeded):

| model | total | B1 | B2 | B3 | B4 |
|---|---|---|---|---|---|
| constant | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5-mer kNN homology transfer | 20.40 | 8.18 | 1.92 | 0.00 | 10.29 |
| GBM, k-mers + handcrafted | 32.43 | 12.92 | 4.45 | 0.00 | 15.07 |
| GBM + kNN feature (stage 1 only) | 33.27 | 12.79 | 4.82 | 0.00 | 15.67 |
| **two-stage, per-cell tuned** | **34.79** | 12.47 | **6.89** | 0.00 | 15.42 |

Reproduced exactly from his code (34.79, tuned parameters identical to his committed config).

On **our** seeded folds (`run_cv.py`, seed 20260101), out of fold: **34.10** — B1 12.34, B2 6.40,
B3 0.00, B4 15.36; per-fold mean 34.88, sd 1.03.

### The number is about 0.4 optimistic, and here is the measurement

His coordinate ascent tunes 12 parameters on the same out-of-fold predictions the score is then
read from. Nested selection — tune on 4/5 of clusters, score the held-out 1/5 with those parameters:

| | total |
|---|---|
| reported (tuned and scored on all rows) | 34.79 |
| **honest (parameters never see the scored rows)** | **34.38 ± 0.60** |
| stage 1 alone | 33.50 ± 1.60 |
| **real gain from stage 2** | **+0.88** |
| selection bias in the headline | +0.41 |

The bias is small because the tuned parameters are stable across folds (`q = 0.7` and
`width = 0.25` in four of five; `alpha` 1.0–1.5). The stage-2 gain is real but modest, and smaller
than the fold-to-fold spread of stage 1 alone — it beats stage 1 in 4 of 5 outer folds.

### Verified independently

| claim | status |
|---|---|
| His scoring code matches ours | **exact** on perfect / random / noisy / constant predictions |
| κ = mean log2 of training actives | exact (0.8518 / 1.0658 / 0.6422) |
| mtubes–tcell ρ = +0.74, hepa anti-correlated −0.36 / −0.38 | +0.744, −0.357, −0.378 |
| 88 rows lack hepa, 86 Picornaviridae, longer, far more active | 88 / 86 / 767 vs 597 nt / 61.4 % vs 9.6 % active in mtubes |
| mtubes left-censored, 15 % within 0.3 of the floor | 14.8 % (tcell 3.9 %, hepa 0.3 %) |
| 1,686 rows, 1,522 clusters, max cluster 17 | exact, 1,446 singletons |

Nothing he claimed failed to reproduce.

## Verdict

**Confirmed.** ADR-0003 moves to accepted. The two-stage structure is the right shape and is now
the default model in `scripts/predict.py`.

Three further findings came out of this run, each now its own decision:

1. **Never calibrate per cell type** (ADR-0004). Measured twice as a net loss, because block 4
   scores differences and per-cell slopes break their monotonicity.
2. **Separate heads per cell type are mandatory** (ADR-0005). hepa is anti-correlated with the other
   two; no shared output level can be right for all three.
3. **Blocks 2 and 3 are one problem.** Best-case RMSE on actives is `sd·√(1−ρ²)`, which at today's ρ
   projects to roughly 1.7 of 15 on the benchmark. Block 3 only starts paying at within-active
   ρ ≈ 0.6–0.7 — exactly what block 2 needs. Stop treating them as separate targets.

## What to try next

In order of measured headroom:

1. **Within-active ranking (24 points left, blocks 2 and 3).** Alignment to a per-family consensus,
   positional mismatch counts, RNA language-model embeddings (convert T→U first — the file is in
   the DNA alphabet), secondary structure. Everything plugs into stage 2 without touching the rest.
2. **Block 1 (8.5 points left).** A dedicated classifier rank-blended into stage 1.
3. **Block 4 (5.6 points left).** Nearly saturated by per-cell-type offsets alone. Leave it.
4. **One cheap correctness check:** `knn_loo` excludes self but not cluster-mates, so the training
   kNN feature is stronger than the test one. Exclude the whole cluster and re-measure (ADR-0005).
