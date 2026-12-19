# Summary of Achievements — Marko (`marko/structure-features` & `marko/mtubes-depth`)

All scores measured on the repository's canonical harness: **5-fold `GroupKFold` on `cluster`, `SEED = 20260101`, `ires.scoring.score`**, zero test-batch leakage.

## Headline Official Leaderboard Progress

| Model | Total (/75) | Acc (/21) | Rank (/18) | Mag (/15) | Disc (/21) | Fold Mean ± SD | Experiment |
|---|---:|---:|---:|---:|---:|---|---|
| `constant` (floor) | `0.0000` | `0.00` | `0.00` | `0.00` | `0.00` | — | — |
| `length_gc` (baseline) | `33.2449` | `12.99` | `5.14` | `0.00` | `15.12` | — | EXP-001 |
| `two_stage_cw` (prior best) | `34.1595` | — | — | `0.00` | `15.44` | — | EXP-003 |
| `two_stage_struct` | `35.7721` | `12.93` | `7.08` | `0.00` | `15.76` | `36.34 ± 1.25` | [EXP-005](../experiments/EXP-005-vienna-structure.md) |
| `two_stage_struct_xgb` | `35.8704` | `13.03` | **`7.12`** | `0.00` | `15.72` | `36.37 ± 1.07` | [EXP-007](../experiments/EXP-007-xgboost-mae-stage2.md) |
| **`two_stage_struct_cc`** | **`35.8928`** | **`13.04`** | `7.03` | `0.00` | **`15.82`** | **`36.52 ± 1.34`** | [EXP-009](../experiments/EXP-009-cross-cell-and-negatives.md) |

**Net gain over prior repository best (`two_stage_cw`, `34.16`):** **`+1.73 pts`** (`+2.65 pts` over `length_gc` `33.24`).

---

## Key Modeling & Engineering Deliverables

1. **61 ViennaRNA + Boltzmann Ensemble + ITAF/AUG Features** ([`src/ires/features/structure.py`](../../src/ires/features/structure.py)):
   - MFE, EFE, `MFE − EFE`, Boltzmann MFE frequency, centroid distance, positional base-pairing probability Shannon entropy (`mean`, `std`, `q90`)
   - Stem/hairpin density, nesting depth, pair spans, 5-bin regional profiles, 5′/3′ accessibility (`unpaired_5p100`, `unpaired_3p100`)
   - Structure × sequence motifs: `GNRA` and `UNCG` tetraloops inside predicted hairpin loops, polypyrimidine tracts (PTBP1), PCBP2 (`C{3,}`), hnRNP A1 (`UAGG`), and 3′ `AUG` spacing & unpaired accessibility
   - Live unseen-sequence folding verified (`5` sequences `300–900 nt`, `11.00 s`, zero NaNs/Infs).

2. **Per-Cell Stage 2 Specialists with Frozen Inference Stats** ([`src/ires/models/structure_specialists.py`](../../src/ires/models/structure_specialists.py)):
   - Eliminated test-batch dependence by freezing Stage 2 z-score stats, gate threshold/width/centre (`t, s, centre`), and global calibration mean from training.
   - Added one-time **`_warn_fallback` `RuntimeWarning`** when `lightgbm`/`xgboost` is missing (prevents silent substitution).
   - Added **`cells=` parameter** so bonus specialists fit only the requested cell head.
   - Added **`cross_cell_w`** (`two_stage_struct_cc`, `w=0.25` `tcell → mtubes` Stage 2 blend, **main task only** — bonus `specialist_mtubes` stays strictly single-cell).

3. **Rigorous Nested-CV & Reopen Audits**:
   - **Nested Stage-2 top-3 selection audit (EXP-005):** **`35.58 / 75`** (only **`−0.19 pts`** below fixed `35.77`); zero-selection all-8 average: **`35.25 / 75`**.
   - **Reopened `ADR-0005` via [`ADR-0007`](../decisions/ADR-0007-reopen-adr0005-mtubes.md):** learned Stage 2 crossed the `0.263` `mtubes` trigger (`lgbm_kmer=0.2880`, `et_ks=0.2721`, specialist ensemble=`0.3070`).

---

## High-Value Scientific & Presentation Findings (Block 5)

1. **`ADR-0002` Hepatocyte Blind Spot Confirmed Independently ([EXP-010](../experiments/EXP-010-adr0002-structure-shuffle.md)):**
   - 61 ViennaRNA structure features alone separate real vs. dinucleotide-shuffled sequences at **`AUC = 0.8748`** (beating all 351 k-mers' `0.850`).
   - Adding structure **sharpened structural specificity** for myotubes (`+0.710 → +0.865 log2`, `87.9%` real > shuf) and T cells (`+0.825 → +1.006 log2`, `91.3%`), while hepatocytes stayed **completely flat (`+0.014 → +0.013 log2`, `48.8%`)**.
   - Independently confirmed by **evolutionary `mfe_zscore`** (5 dinucleotide shuffles, 8,430 folds): `mean(z) = −3.140` overall (`45.0% < −2`, `35.9% < −3`); actives vs. inactives are **`−3.46 vs −3.10`** (`mtubes`), **`−3.99 vs −2.96`** (`tcell`), and **`−3.10 vs −3.13`** (`hepa`).

2. **Circular RNA Back-Splice Junction Physics ([EXP-008](../experiments/EXP-008-mtubes-circular-length.md)):**
   - Unpaired/accessible back-splice junctions correlate positively with active IRES translation with the **exact same sign in all three cell types**: `junction_paired_frac_20` = **`−0.1713`** (`mtubes`), **`−0.0686`** (`tcell`), **`−0.0643`** (`hepa`); `mfe_circ_minus_lin` = **`+0.0679` / `+0.1020` / `+0.0535`**.
   - 4-feature circular-junction `Ridge` alone hits **`active_rho = +0.1449`** on `mtubes`.

3. **3′ Decoy `AUG` Traps & Contrastive Panel Similarity:**
   - 3′-tail (last 150 nt) `AUG` density correlates negatively with active translation in all three cells (`tcell −0.2592`, `mtubes −0.1260`, `hepa −0.1012`).
   - Zero-training contrastive `strong_minus_weak` 5-mer similarity hits **`active_rho = +0.2870`** on `mtubes`.

4. **Best Single-Model Stage 2 Spearman `ρ` Records ([EXP-007](../experiments/EXP-007-xgboost-mae-stage2.md)):**
   - `mtubes`: **`lgbm_kmer = 0.2880`** (specialist + `0.25*tcell`: **`0.3340`**)
   - `tcell`: **`xgb_mse_struct = 0.5583`** (specialist ensemble: **`0.5749`**)
   - `hepa`: **`xgb_mae_ks = 0.5662`** (overall single-model mean best: `xgb_mae_kmer = 0.4413`)

---

## Clean Negative Results Documented (Preventing Duplicated Work)

| Experiment | Measured Result | Why Retired |
|---|---|---|
| **Stage 1 binary classifier (`cb_clf_hs`)** | Best `S1` Acc **`13.21 / 21`**, total **`28.08 / 75`** | Dropped `S4` discrimination to `11.36` (`−4.4 pts`) |
| **`mtubes` Stage 1 floor clip (`-2.5`)** | `mtubes` AUPRC `0.507 → 0.525`, total **`33.16 / 75`** | Dropped `S4` discrimination to `12.90` (`d=−2.70, p=0.000`) |
| **Stage 2 rank-transformed target** | **`35.67 / 75`** (`mtubes` S2 `0.316 → 0.273`) | `d=−0.22, p=0.283` vs raw `log2` |
| **Frozen pooled RNA-FM (`multimolecule/rnafm`)** | `Ridge`/`SVR`/`kNN` `0.12–0.21` mean `ρ`; `33.82 / 75` | Mean-pooling over 600–1,000 nt dilutes local motifs; hurt `mtubes` |
| **TabNet Stage 2 (L4 GPU)** | `0.104–0.173` mean `ρ` (vs `0.441` `XGB MAE`) | Severe small-`N` overfitting (~140–200 actives/fold) |
| **Raw `+10` circular / `+band` / `+3p` cols in trees** | `mtubes` `0.316 → 0.292` (`p=0.111`); `tcell` `−0.014` (`p=0.038`) | Extra raw columns dilute splits at small `N` |
| **CatBoost standalone** | `0.4235` mean S2 `ρ` | Slightly behind `XGBoost`/`LightGBM` and ~10× slower on CPU |

---

## Reproducibility & Status
- Unit tests: **`38 passed`** (`pytest`).
- Read-only directories (`Data/`, `Task/`, `Submission/`) untouched; derived caches stay git-ignored in `work/` (`structure_features.csv`, `structure_features_shuf0.csv`, `circular_features.csv`, `mfe_zscore.csv`, `rnafm_{mean,max}.npy`).
