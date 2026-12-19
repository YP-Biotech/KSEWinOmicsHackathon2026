# EXP-006 — XGBoost MSE/MAE Stage 2 specialists & CatBoost/classifier ablation

- **Date:** 2026-12-19
- **Author:** Marko
- **Under decision:** ADR-0001, ADR-0003, ADR-0004, ADR-0006, ADR-0007
- **Command:** `python scripts/run_cv.py --model two_stage_struct_xgb --note "EXP-006: raw-scale Stage 1 + XGBoost MSE/MAE Stage 2 specialists"`

## Hypothesis

1. Stage 2 optimizes MSE even though Block 2 (`18 pts`) is pure Spearman rank (`ADR-0006`). Switching to **MAE loss** (`reg:absoluteerror`) reduces outlier pull and should improve within-active Spearman `ρ`.
2. **CatBoost** (oblivious trees) and **XGBoost** may add small-`N` diversity over `LightGBM`/`HGB` in both Stage 1 and Stage 2.
3. Dedicated **binary classifiers** (`active = y > 0`) should improve Stage 1 AUPRC (`S1`), though probability outputs may weaken `S4` discrimination.

## Official Result (`two_stage_struct_xgb`, 5-fold GroupKFold, `SEED = 20260101`)

| Model | Total (/75) | Acc (/21) | Rank (/18) | Mag (/15) | Disc (/21) | Fold Mean ± SD |
|---|---:|---:|---:|---:|---:|---|
| `constant` (floor) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — |
| `length_gc` (EXP-001) | 33.24 | 12.99 | 5.14 | 0.00 | 15.12 | — |
| `two_stage_cw` (EXP-003) | 34.16 | — | — | 0.00 | 15.44 | — |
| `two_stage_struct` (EXP-005) | 35.77 | 12.93 | 7.08 | 0.00 | **15.76** | 36.34 ± 1.25 |
| **`two_stage_struct_xgb` (EXP-006)** | **35.87** | **13.03** | **7.12** | 0.00 | 15.72 | **36.37 ± 1.07** |

Per-fold totals: `[37.12, 37.10, 36.39, 36.93, 34.30]` (hard Fold 5 improved `+0.43` from `33.87`, SD tightened from `1.25` to `1.07`).

Per-cell breakdown:

| Cell | `n` | `n_active` | `AUPRC` | `acc_pts` | `rho` (actives) | `rank_pts` | `rmse` | `R_hi` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mtubes` | 1686 | 207 | 0.5027 | 3.03 | 0.1853 | 1.11 | 1.1288 | 0.4911 |
| `tcell` | 1686 | 300 | 0.7773 | 5.10 | 0.4927 | 2.96 | 1.2317 | 0.6976 |
| `hepa` | 1598 | 895 | 0.8676 | 4.89 | 0.5093 | 3.06 | 0.4009 | 0.3858 |

## Full Ablation Summary (same folds, seed `20260101`)

### Stage 1 alone
- `cb_clf_hs` (binary classifier): **best `S1` accuracy `13.21 / 21`** (`AUPRC = [0.512, 0.752, 0.888]`), but loses `disc` (`11.36`) because probabilities drop cell-type magnitude offsets.
- `mix_old(hs_lh + ks_l)` (raw `log2` scale): **`34.12 / 75`** (`acc 12.89`, `rank 5.31`, `disc 15.91`).
- Standalone regressors: `xgb_hs 33.33` > `xgb_ks 33.24` > `lgbm_ks 33.04` > `cb_hs 32.65` > `cb_ks 32.39`.

### Stage 2 within-active Spearman `ρ` (top models)
| Model | `mtubes` | `tcell` | `hepa` | Mean `ρ` |
|---|---:|---:|---:|---:|
| **`xgb_mae_kmer`** | 0.2367 | 0.5297 | 0.5576 | **`0.4413`** |
| `lgbm_kmer` | **`0.2880`** | 0.4876 | 0.5343 | 0.4366 |
| `xgb_mse_kmer` | 0.2400 | 0.5121 | 0.5302 | 0.4274 |
| `hgb_kmer` | 0.2316 | 0.5095 | 0.5380 | 0.4264 |
| **`xgb_mae_ks`** | 0.1929 | 0.5162 | **`0.5662`** | 0.4251 |
| `cb_rmse_kmer` | 0.2517 | 0.4974 | 0.5214 | 0.4235 |
| **`xgb_mse_struct`** | 0.1309 | **`0.5583`** | 0.5097 | 0.3996 |
| `xgb_mae_struct` | 0.0777 | 0.5572 | 0.5419 | 0.3923 |
| `cb_mae_kmer` | 0.1799 | 0.4603 | 0.5486 | 0.3963 |

## Key takeaways
1. **`XGBoost` with `MAE` loss** set new single-model records on **`hepa` (`0.5662`)** and overall mean `ρ` (`0.4413`).
2. **Keep Stage 1 in raw `log2` units** before gating: z-scoring `p1` caused a `~1.0 pt` drop in `disc` (`15.76 -> 14.79`).
3. **CatBoost** was solid (`0.4235` mean Stage 2 `ρ`, best standalone Stage 1 classifier accuracy `13.21`), but ~10× slower on CPU than `XGBoost`/`LightGBM` and omitted from `two_stage_struct_xgb`.
4. Note for packaging: `two_stage_struct_xgb` gracefully falls back to `HGB` if `xgboost` is not installed, so add `xgboost` (and `lightgbm`) to `environment.yml` when promoting to default submission.

## Negative result: TabNet on Stage 2 (`ires-l4` GPU)
Benchmarked `TabNetRegressor` (`n_d=8, n_a=8, n_steps=3`, internal 85/15 early stopping, same 5-fold cluster CV, `SEED = 20260101`):
- `tabnet_struct` (72 dims): `mtubes 0.1472`, `tcell 0.1776`, `hepa 0.1942` (mean **`0.1730`**)
- `tabnet_kmer` (351 dims): `mtubes 0.0850`, `tcell 0.1512`, `hepa 0.1159` (mean **`0.1174`**)
- `tabnet_ks` (412 dims): `mtubes 0.0927`, `tcell 0.0878`, `hepa 0.1327` (mean **`0.1044`**)

At `~140–200` actives per training fold, shallow regularized GBDTs (`XGBoost MAE 0.4413`, `LightGBM 0.4366`) decisively beat TabNet; not added to the pipeline.
