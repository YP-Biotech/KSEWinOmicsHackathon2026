# EXP-009 — Five attempts to buy points by reparameterising, and the one principle that killed all of them

- **Date:** 2026-12-19
- **Author:** Andris
- **Commit:** d77f5c1 (branch `claude/neural-sequence-view`)
- **Under decision:** ADR-0004, ADR-0006; motivates ADR-0009
- **Command:** analysis scripts over `ires.validation.grouped_folds` + `ires.scoring.score`;
  no new registered model, so no leaderboard row.

## Hypothesis

Blocks 1 and 2 are starved of within-active ρ while stage 2 demonstrably *has* more ρ than the
blend uses. Re-routing, re-parameterising or re-mixing the existing predictions should recover it.

## What was tried, and what each returned

| # | Idea | Result | Verdict |
|---|---|---|---|
| 1 | Per-cell-type model routing ("MoE") | oracle ceiling **+0.273**, chosen on the test fold, against −0.19 of carried selection bias | dead |
| 2 | Higher-resolution homology (13-mer Jaccard vs 5-mer cosine) | detector AUC **0.815 vs 0.835** (mtubes), **0.847 vs 0.869** (tcell) | worse |
| 3 | Organism-mean transfer | out-of-fold ρ **0.162 / 0.084 / 0.011** against 0.185 / 0.493 / 0.509 | worse |
| 4 | Direct Δ model instead of differencing per-cell predictions | mean ρ_Δ 0.736 vs 0.729 = **+0.14 pts** | noise |
| 5 | Rank-space blending instead of value-space | **33.23 vs 34.17** = −0.94 | worse |

Supporting measurements:

- 5-mer cosine is **not saturated** among the 207 myotube actives (pairwise median 0.564, p90
  0.729, nothing above 0.9), so idea 2 had no resolution problem to solve. Similarity against
  |Δ activity| among actives is **+0.02** — independent confirmation of EXP-003 Result 2.
- `approx_organism` explains R² = **0.240** of within-active myotube variance and 0.361 of
  hepatocyte, both above what the models reach — but nearest-neighbour organism inference is only
  **39 %** accurate and 52 % of the myotube active organism groups are singletons, so the ceiling
  is real and unreachable.
- Myotube within-active ρ is 0.185 and **length alone gives 0.167**. Essentially the whole
  myotube stage-2 signal is sequence length.
- Noise is not the constraint: at the 0.1247 assay SEM, the noise-limited max ρ is ~0.98.

## The inefficiency that motivated idea 5, and why it cannot be collected

Within-active ρ of each component against the tuned blend:

| cell | stage 1 | stage 2 | tuned blend |
|---|---|---|---|
| mtubes | −0.007 | **0.270** | 0.120 |
| tcell | 0.257 | **0.524** | 0.453 |
| hepa | 0.431 | **0.536** | 0.503 |

The blend sits below pure stage 2 everywhere — about 1.5 points of block 2 given up. Idea 5 did
recover some of it (block 2 6.46 → 6.79) and **paid 1.28 for it out of block 4**
(discrimination 15.41 → 14.13). Net −0.94.

## Verdict

Refuted, all five. More importantly they are not five independent failures — they are one:

> **Block 4 pins the value scale.** Blocks 1, 2 and 4 are served by a single submitted number per
> sequence per cell type. Any transformation applied *per cell type* — affine calibration, a
> shrinkage-optimal scale, a rank mapping, a swapped model — changes Δlog2 non-uniformly and is
> charged to block 4. Measured exchange rates, all unfavourable: oracle affine −4.0 (ADR-0004);
> per-cell shrinkage −1.3 (ADR-0004); a dedicated classifier +0.18 on block 1 for −4.4 on block 4
> (Marko's `cb_clf_hs`); rank-space blending +0.33 on block 2 for −1.28 on block 4 (here).

Four independent attempts, four losses, same mechanism. **Reparameterisation is closed.** Only a
change in the underlying ρ — that is, new information — moves the score now.

## What to try next

Only genuinely new information sources remain:

1. **Pretrained RNA language model embeddings** (RNA-FM, RiNALMo) as frozen features into stage 2.
   This is the one untried *information* source and it is categorically different from EXP-008's
   CNN: the CNN had to learn a representation from 1,365 sequences, an RNA-LM brings millions.
   Blocked from this sandbox (`huggingface.co` is not on the proxy allow-list) — run it on a
   laptop, or allow the host.
2. **Domain-level structure features** rather than global ViennaRNA aggregates — the type I IRES
   domains II–VI are what determine activity. Marko's area.

Do **not** try: another estimator on the existing feature matrix, another gate parameterisation,
another routing scheme, or anything that rescales a single cell type.
