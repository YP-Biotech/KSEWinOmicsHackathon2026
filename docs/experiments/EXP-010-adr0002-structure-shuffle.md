# EXP-010 — ADR-0002 structure shuffle diagnostic & evolutionary MFE z-score

- **Date:** 2026-12-19
- **Author:** Marko
- **Under decision:** ADR-0001, ADR-0002, ADR-0006
- **Artifacts:** `work/mfe_zscore.csv` (1,686 × 6, 5 dinucleotide shuffles, 0 NaNs), `work/structure_features_shuf0.csv` (1,686 × 62, 0 NaNs)

## Hypothesis

[EXP-004](EXP-004-negative-set-controls.md) showed that our k-mer model is structure/order-specific for myotubes (`+0.710 log2`) and T cells (`+0.825 log2`), **but not for hepatocytes (`+0.014 log2`)**. [ADR-0002](../decisions/ADR-0002-negative-set.md) requires re-running this check after ViennaRNA structure features land: if the hepatocyte delta stays near zero while the other two grow, that proves the `hepa` blind spot is a property of the **biology/assay**, not missing folding features.

We also computed the gold-standard **evolutionary folding z-score** (`(MFE_real − μ_shuf) / σ_shuf`) from 5 exact dinucleotide-preserving shuffles per sequence (`ires.external.negatives.dinucleotide_shuffle`, `SEED = 20260101`, ViennaRNA 2.8.0).

## Result 1 — Structure features separate real from dinucleotide shuffles

5-fold cluster-grouped CV (every sequence and its shuffle share a `cluster` id):
- **61 ViennaRNA structure features alone:** **`AUC = 0.8748`** *(vs. EXP-004: all 351 k-mers `0.850`, 1–2mers calibration check `0.500`)*

## Result 2 — Mandatory ADR-0002 shuffle delta (`two_stage_struct`, real − shuffle in `log2`)

| Cell | All seqs `mean Δ` (`real > shuf`) | **Actives `mean Δ`** (`real > shuf`) | EXP-004 k-mer ref (actives) |
|---|---|---|---|
| **`mtubes`** | `+0.2734` (`67.3%`) | **`+0.8650`** (`87.9%`) | `+0.710` (`87.9%`) |
| **`tcell`** | `+0.2866` (`63.3%`) | **`+1.0062`** (`91.3%`) | `+0.825` (`91.0%`) |
| **`hepa`** | `−0.0082` (`44.7%`) | **`+0.0133`** (`48.8%`) | **`+0.014`** (`52.4%`) |

Adding ViennaRNA **sharpened structural specificity** on myotubes (`+0.710 → +0.865`) and T cells (`+0.825 → +1.006`), while hepatocytes stayed **completely flat (`+0.014 → +0.013`)**.

## Result 3 — Independent confirmation from evolutionary MFE z-score

Across all 1,686 sequences (8,430 folded dinucleotide shuffles): **`mean(z) = −3.140`**, **`median(z) = −1.927`**, **`45.0%` have `z < −2`**, **`35.9%` have `z < −3`**.

| Cell | `mean(z)` **actives** | `mean(z)` **inactives** | `AUPRC(−z)` vs `AUPRC(+z)` | `active_rho(z)` |
|---|---:|---:|---:|---:|
| **`mtubes`** | **`−3.463`** | `−3.095` | **`0.140`** vs `0.096` | `−0.0556` |
| **`tcell`** | **`−3.990`** | `−2.956` | **`0.235`** vs `0.129` | `+0.0516` |
| **`hepa`** | **`−3.104`** | `−3.128` | `0.559` vs **`0.600`** | `+0.0177` |

## Verdict (presentation-ready finding for Block 5)

Two independent measurements — **(1) `two_stage_struct` dinucleotide-shuffle delta** and **(2) evolutionary `mfe_zscore`** — converge on the exact same result:

- **Myotubes and T cells genuinely depend on evolved RNA secondary structure** (actives drop by **`0.87–1.01 log2`** when shuffled and carry `z = −3.46` / `−3.99`).
- **Hepatocytes do not** (actives change by **`+0.013 log2`** when shuffled and show zero `mfe_zscore` separation, `−3.104 vs −3.128`). **The `hepa` blind spot flagged in EXP-004 is confirmed — not caused by missing secondary structure features.**
