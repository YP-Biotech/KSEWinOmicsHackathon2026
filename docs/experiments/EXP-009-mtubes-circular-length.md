# EXP-009 — Depth on myotubes: circular RNA folding (`RNA.circfold`) & length-band features

- **Date:** 2026-12-19
- **Author:** Marko
- **Under decision:** ADR-0001, ADR-0006, ADR-0007
- **Artifacts:** `work/circular_features.csv` (1,686 × 11, 0 NaNs, ViennaRNA 2.8.0 `RNA.circfold`)

## Hypothesis

1. **Circular topology:** Previous features folded sequences linearly (`RNA.fold`), whereas the target modality is circRNA (no free 5′/3′ ends). `RNA.circfold` captures circularization stabilization (`mfe_circ − mfe_lin`) and back-splice junction accessibility.
2. **Length band:** Myotube actives sit in a tight band (`q10=625, med=743, q90=814 nt` vs `300–1000 nt` overall). Leak-free length-band & length-residualized structure features fit inside each training fold should help `mtubes`.

## Result 1 — Universal biophysical signal in circular back-splice junctions

Univariate Spearman `ρ` **within true actives** shows the **exact same sign across all three cell types**:

| Circular feature | `mtubes` (207) | `tcell` (300) | `hepa` (895) |
|---|---:|---:|---:|
| **`junction_paired_frac_20`** | **`−0.1713`** | **`−0.0686`** | **`−0.0643`** |
| `junction_paired_frac_50` | `−0.0946` | `−0.0407` | `−0.0818` |
| `junction_cross_pairs` | `−0.1385` | `−0.0647` | `−0.0684` |
| `junction_cross_frac` | `−0.1423` | `−0.0789` | `−0.0599` |
| **`mfe_circ_minus_lin`** | **`+0.0679`** | **`+0.1020`** | **`+0.0535`** |

A 4-feature standalone `Ridge` on `[junction_paired_frac_20, junction_cross_pairs, junction_cross_frac, mfe_circ_minus_lin]` achieves **`active_rho = +0.1449`** on `mtubes` alone.

## Result 2 — Paired 5-fold cluster CV ablation (same folds, `SEED = 20260101`)

### Stage 1 `mtubes` (`LGBMRegressor`)
| Variant | AUPRC | `active_rho` |
|---|---:|---:|
| `s1_base` (`hs`) | 0.4924 | 0.0828 |
| **`s1_circ` (`+10 circular`)** | **`0.5045`** | 0.0627 |
| `s1_band` (`+band+resid`) | 0.4948 | 0.0853 |
| `s1_all` (`+circ+band+resid`) | 0.4825 | 0.0994 |

### Stage 2 (adding raw columns directly to small-`N` trees)
| Cell / Variant | Pooled `ρ` | Δ vs base | Paired `p` |
|---|---:|---:|---:|
| `mtubes` `base_spec` (EXP-005) | **`0.3161`** | — | — |
| `mtubes` `+10 circ` | `0.2917` | `−0.0250` | `0.111` |
| `mtubes` `+band + resid` | `0.2942` | `−0.0307` | `0.229` |
| `mtubes` `+circ + band + resid` | `0.2794` | `−0.0427` | `0.126` |
| `tcell` `hgb_struct` → `+10 circ` | `0.5478 → 0.5002` | `−0.0476` | — |
| **`hepa` `hgb_ks` → `+10 circ`** | `0.5286 → 0.5372` | **`+0.0086`** | — |

## Verdict

- **Do NOT stuff 10–20 extra raw columns into the small-`N` Stage 2 trees.** On ~165–240 actives per fold (`mtubes`/`tcell`), extra raw columns dilute tree splits and hurt CV.
- **Keep the biophysical finding for the presentation (Block 5, 15 pts):** accessible/unpaired circular back-splice junctions correlate positively with active IRES translation in **all three cell types** (strongest in `mtubes`, `ρ = −0.1713`), and `+circ` raises `mtubes` Stage 1 AUPRC (`0.4924 → 0.5045`) and `hepa` Stage 2 (`0.5286 → 0.5372`).
- **Engineering landed alongside:** `_warn_fallback()` (one-time `RuntimeWarning` when `lightgbm`/`xgboost` falls back to `HGB`) and `cells=` parameter on `structure_specialists.predict_fn`.


---

## Review (Ivan, 2026-12-19)

Merged, renumbered from EXP-008 (the headroom analysis had taken it — two collisions in a row now;
check `docs/experiments/` before you number one).

**Both engineering asks landed and both are useful.** `_warn_fallback()` closes the hole that cost
me a bad verification, and `cells=` means `specialist.py` can stop fitting two heads it discards.

**The negative result is the right call and well evidenced.** Ten to twenty raw columns into trees
fitted on ~165–240 actives dilutes the splits; all three myotube stage-2 variants came out below
base, and you shipped none of them. That is the behaviour the contract asks for.

### On the biophysical finding — present it, but not as established

This is the part headed for the presentation, so it needs its error bars. Your fifteen
feature × cell-type tests, with Spearman `z = ρ·√(n−1)`:

| | uncorrected `p < 0.05` | after Bonferroni (×15) |
|---|---:|---:|
| tests clearing | 5 of 15 | **0 of 15** |

The best any feature manages is `junction_paired_frac_20` on myotubes, `p = 0.014`, which becomes
`0.209` corrected. So **no single feature here is individually significant.**

What *does* carry weight: 5 of 15 clearing `p < 0.05` against 0.75 expected by chance, and the sign
agreeing across all three cell types. The sign agreement is worth more than it looks, because
hepatocytes anti-correlate with the other two in the measurements (−0.357, −0.378) — hepatocytes
agreeing is not automatic the way myotubes and T cells agreeing is (they correlate at +0.744).

So the honest claim is: *a weak, directionally consistent association between back-splice junction
accessibility and IRES activity, coherent with ribosome access needing an unpaired junction, not
individually significant after multiple-testing correction.* State it that way in the presentation.
The brief rewards an explicit account of limitations, and a team that puts correct error bars on
its own best biological story reads as more credible than one asserting a p-value it does not have.
A reviewer who knows the field will run this arithmetic in their head.

### Where to go next

Not more myotube ρ. [EXP-008](EXP-008-headroom.md), published while you were working, relocates the
target: block 4's shortfall is almost entirely the **myotube/T-cell pair** at ρ(Δlog2) `0.5144`,
against `0.8447` and `0.8862` for the two hepatocyte pairs. Closing that one pair is worth **+2.89**
— more than the last three experiments put together — and your circular features may well be
relevant to it, since the question is what makes these two otherwise-similar cell types differ.
