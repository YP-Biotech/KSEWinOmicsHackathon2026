# EXP-005 — ViennaRNA structure + ITAF features with per-cell Stage 2 specialists

- **Date:** 2026-12-19
- **Author:** Marko
- **Under decision:** ADR-0001, ADR-0003, ADR-0004, ADR-0005
- **Command:** `python scripts/run_cv.py --model two_stage_struct --note "EXP-005: 61 ViennaRNA structure + ITAF features, per-cell specialists, frozen gate stats"`

## Hypothesis

IRES activity is governed by RNA secondary/tertiary structure and ITAF binding rather than linear k-mers alone. Adding compact **ViennaRNA** features (thermodynamics, Boltzmann ensemble stability, 5-bin regional pairing/entropy profiles, GNRA/UNCG tetraloops inside predicted hairpin loops, ITAF motifs, and 3′ `AUG` accessibility) and pairing each cell type with its best-performing **Stage 2 specialist** (fixing the test-batch gate dependence from `two_stage.py`) should beat `two_stage_cw` (`34.16 / 75`) without tuning-set leakage.

## Method

- **Features (`src/ires/features/structure.py`, 61 dims, cached in `work/structure_features.csv`):**
  - MFE, EFE, `MFE - EFE`, Boltzmann MFE frequency, centroid distance, positional pairing-probability Shannon entropy (`mean`, `std`, `q90`)
  - Stem/hairpin density, max/mean stem length, max loop length, nesting depth, pair spans, 5-bin regional pairing & entropy profiles, 5′/3′ accessibility (`unpaired_5p100`, `unpaired_3p100`)
  - Structure × sequence motifs: `GNRA` and `UNCG` tetraloops inside predicted hairpin loops, polypyrimidine tracts (PTBP1), PCBP2 (`C{3,}`), hnRNP A1 (`UAGG`), and 3′ `AUG` distance & unpaired accessibility
- **Model (`src/ires/models/structure_specialists.py`, `two_stage_struct`):**
  - **Stage 1 (all rows, cluster-wise LOO 5-mer kNN per ADR-0005):** `0.25 * hs_lgbm + 0.25 * hs_hgb + 0.50 * ks_lgbm`
  - **Stage 2 (true actives only, per-cell specialists):**
    - `mtubes`: `lgbm_kmer + et_ks + knn_k5`
    - `tcell`: `hgb_struct + lgbm_struct + hgb_ks`
    - `hepa`: `hgb_ks + lgbm_ks + lgbm_kmer`
  - **Fixed, zero-tuning gate (`alpha=0.75, q=0.70, width=0.35`)** with gate stats (`t, s, centre`), Stage 2 z-score stats, and global calibration mean (`scale=0.25`, ADR-0004) **frozen from training** so inference is batch-independent.

## Official Result (5-fold GroupKFold on `cluster`, `SEED = 20260101`)

| Model | Total (/75) | Accuracy (/21) | Rank (/18) | Magnitude (/15) | Discrimination (/21) |
|---|---:|---:|---:|---:|---:|
| `constant` (floor) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `length_gc` (EXP-001) | 33.24 | 12.99 | 5.14 | 0.00 | 15.12 |
| `two_stage` (EXP-002, ~+0.4 optimistic) | 34.10 | — | — | 0.00 | 15.36 |
| `two_stage_cw` (EXP-003) | 34.16 | — | — | 0.00 | 15.44 |
| **`two_stage_struct` (EXP-005)** | **35.77** | **12.93** | **7.08** | 0.00 | **15.76** |

Per-fold totals: `[36.91, 37.32, 36.64, 36.94, 33.87]` (**mean `36.34`, sd `1.25`**).

Per-cell breakdown:

| Cell | `n` | `n_active` | `AUPRC` | `acc_pts` | `rho` (actives) | `rank_pts` | `rmse` | `R_hi` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mtubes` | 1686 | 207 | 0.5016 | 3.02 | 0.1955 | 1.17 | 1.1309 | 0.4911 |
| `tcell` | 1686 | 300 | 0.7672 | 5.02 | 0.4784 | 2.87 | 1.2332 | 0.6976 |
| `hepa` | 1598 | 895 | 0.8671 | 4.89 | 0.5068 | 3.04 | 0.4007 | 0.3858 |

## Ablations (same folds, seed `20260101`)

### Stage 1 alone (`LGBMRegressor`)
- `k-mers only` (351 dims): `33.01` (`acc 12.60`, `rank 4.75`, `disc 15.67`)
- **`hand + structure only` (72 dims):** **`33.43`** (`acc 12.95`, `rank 5.13`, `disc 15.35`)
- `k-mers + structure` (412 dims): `33.15` (`acc 12.73`, `rank 4.71`, `disc 15.71`)

### Stage 2 specialist within-active Spearman `ρ`
- `mtubes`: `lgbm_kmer=0.2880`, `et_ks=0.2721`, `knn_k5=0.2628` → **ensemble `0.3070`** *(beats ADR-0005's `0.263` reopen trigger)*
- `tcell`: **`hgb_struct=0.5478`**, `lgbm_struct=0.5260`, `hgb_ks=0.5164` → **ensemble `0.5704`** *(`+0.060` over `lgbm_kmer` `0.4876`)*
- `hepa`: `hgb_ks=0.5385`, `lgbm_ks=0.5325`, `lgbm_kmer=0.5343` → **ensemble `0.5451`**

### Negative result: frozen mean/max-pooled RNA-FM (`multimolecule/rnafm`)
Extracted on an L4 GPU (`T -> U`, all 1,686 sequences, zero truncation since `max_len=1000 < 1024`). Cached in `work/rnafm_{mean,max}.npy`.
- Standalone `Ridge`/`SVR`/`kNN` on RNA-FM pooled vectors scored **`0.12–0.21`** mean Stage 2 `ρ` (vs `0.42–0.44` for k-mer trees).
- Adding PCA-48 RNA-FM slightly helped `tcell` (`0.4876 -> 0.5011`) and `hepa` (`0.5343 -> 0.5379`), and Stage 1 accuracy (`12.60 -> 12.67`), **but hurt `mtubes` (`0.2880 -> 0.2287`)**. Not included in `two_stage_struct`.

## Top biological features (Stage 2 `LGBM` on `hand + structure`)
- **`mtubes`:** `pyr`, `unpaired_5p100`, `bin_ent_std`, `span_mean_norm`, `gnra_seq_density`
- **`tcell`:** `len`, `stem_density`, `pair_frac`, `span_max_norm`, `bin_ent_std`, `hairpin_density`, `ptb_density`
- **`hepa`:** `len`, `last_aug_unpaired`, `three_prime_u`, `dist_last_aug_norm`, `bin_ent_std`, `hnrnp_density`

## Limitations & next checks
1. **Live ViennaRNA folding verified:** tested folding 5 unseen DNA sequences (`300–900 nt`, not in `work/structure_features.csv`) with ViennaRNA 2.8.0 in `11.00 s` with zero NaNs/Infs. Note `environment.yml` already pins `viennarna=2.6`.
2. **Nested Stage-2 specialist selection audit (zero outer-fold peeking):** re-selecting the top-3 Stage-2 models per cell type *strictly inside the 4 inner folds* scored **`35.58 / 75`** (`acc 12.80`, `rank 7.07`, `disc 15.71`) — only **`-0.19 pts`** below the fixed `35.77` ensemble! Even a **zero-selection ALL-8 average** scored **`35.25 / 75`** (`+1.09` above `two_stage_cw`). Inner-fold top-3 stability:
   - `mtubes`: `lgbm_kmer` (5/5), `et_ks` (5/5), `knn_k5` (4/5)
   - `tcell`: `hgb_struct` (5/5, always #1), `hgb_ks` (3/5), `lgbm_struct` (3/5)
   - `hepa`: `hgb_kmer` (5/5), `lgbm_kmer` (4/5), `lgbm_ks` (4/5)
3. **ADR-0002 diagnostic pending:** fold dinucleotide-shuffled sequences with ViennaRNA and re-run `scripts/analyze_negatives.py` to test whether structure features move the hepatocyte shuffle delta above `+0.014`.
4. **ADR-0005 reopened as [ADR-0007](../decisions/ADR-0007-reopen-adr0005-mtubes.md):** `mtubes` Stage 2 `ρ` crossed `0.263` (`0.288` learned, `0.307` ensemble); keep MMseqs2/BLAST deferred.
