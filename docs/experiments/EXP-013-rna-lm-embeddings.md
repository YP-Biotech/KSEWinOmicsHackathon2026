# EXP-013 — Frozen RNA-FM embeddings add nothing over 4-mer counts

- **Date:** 2026-12-19
- **Author:** Andris
- **Commit:** 553703b (branch `claude/neural-sequence-view`)
- **Under decision:** ADR-0010 (which named this as the one untried information source)
- **Command:** `python scripts/run_cv_embeddings.py --emb work/rna_embeddings_rnafm.npz --blocks mean,max --pca 64`

## Hypothesis

EXP-011's CNN failed because it had to learn a representation from 1,365 training sequences. A
pretrained RNA language model brings millions of sequences of prior, so frozen RNA-FM embeddings
fed to stage 2 should raise within-active ρ where a from-scratch model could not.

## Setup

`multimolecule/rnafm` (100M parameters, hidden 640) run on Colab — `huggingface.co` is not on the
agent sandbox's proxy allow-list. The notebook (`docs/notebooks/rna_lm_embeddings.ipynb`) takes
`guid` and `sequence` only; **no label touches the extraction**, so there is no leakage path.
Seven pooled blocks saved per sequence: mean, max, CLS and four positional bins, 4,480 dims in
float16.

Embeddings joined on `guid` (loader raises on any mismatch rather than reindexing), reduced by PCA
fitted **inside each training fold**, concatenated to the existing feature matrix for stage 2.
Stage 1, the gate parameters and the global scale are unchanged from the tuned config.

File integrity checked before use: 1,686 × 4,480, no NaN or inf, all seven blocks with
non-degenerate spread (sd ≈ 0.50 each). The negative below is not a broken extraction.

## Result

| configuration | out-of-fold | per-fold sd |
|---|---|---|
| baseline, no embeddings | **34.17** | 0.91 |
| **noise control** — 64 PCA dims of Gaussian noise | 33.90 | 0.91 |
| rnafm, mean+max, PCA 64 *(pre-registered primary)* | **34.12** | 0.93 |
| rnafm, mean only, PCA 640 (no reduction) | 33.71 | 1.08 |
| rnafm, all seven blocks, PCA 256 | 34.10 | 1.12 |

Per-cell at the primary configuration: within-active ρ 0.136 / 0.442 / 0.495 against the
baseline's 0.120 / 0.453 / 0.503. AUPRC 0.492 / 0.736 / 0.849 against 0.486 / 0.739 / 0.852.

The noise control is the number that matters. **RNA-FM beats shape-matched random vectors by
+0.22 and loses to using no embeddings at all.** Three reduction settings, including none,
reproduce it; the unsupervised-PCA concern is therefore not the explanation.

## Verdict

**Refuted.** A 100M-parameter RNA foundation model, pretrained on millions of non-coding RNAs,
carries no usable information about viral IRES activity beyond what counting 4-mers already
provides in this pipeline.

Worth stating plainly because it is not the expected result: the failure in EXP-011 was *not*
mainly a data-scarcity problem. Importing millions of sequences of prior does not fix it either.
Both point the same way — the limit is what whole-sequence representations can say about this
assay, not how much pretraining went into them.

Caveat on scope: only RNA-FM was tested. RiNALMo (650M) is the stronger model and was not run. It
is ~10 minutes on a T4 and would make the claim "we tested the best available RNA LM" rather than
"we tested an RNA LM" — worth it for the write-up, not expected to change the number.

## What to try next

This closes item 1 of EXP-012's two remaining leads. Item 2 — **domain-level structure features**
(type I IRES domains II–VI, rather than global ViennaRNA aggregates) — is the only named
information source left, and it is Marko's area.

Do not re-run this with different pooling, a different reduction or a deeper layer. Three
configurations spanning no-reduction to aggressive reduction all land within 0.5 of the noise
control, and each further variant adds selection bias to a pool already carrying −0.19.
