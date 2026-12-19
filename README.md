# IRES activity prediction — team solution

In silico screening pipeline that takes an RNA sequence and a target cell type and predicts its
IRES activity relative to a PV IRES reference. Built for the KSE Winter Omics Hackathon 2026
(partner: Yuria-Pharm). The organizers' task description, data and scoring leaflet are in
[`Task/`](Task/), [`Data/`](Data/) and [`Submission/`](Submission/) and are **read-only**.

**This README is the team's single source of truth.** If a strategic choice is not written down
here or in [`docs/decisions/`](docs/decisions/), it is not a team decision — it is one person's
opinion living in one person's chat history. How we work is the next section — read it before
your first commit, and point your AI agent at [`CLAUDE.md`](CLAUDE.md), which it loads itself.

## How we work

Most of us are working through an AI agent. That is fine — it is also why this repository is
organised the way it is. Several agents, each seeing only its own chat, will happily re-decide
the same question several different ways. Written decisions are what stop that.

```mermaid
flowchart LR
    R(["README.md — the spine"])
    A["1 · Read context"]
    D["2 · Open decision record"]
    B["3 · Build on a branch"]
    S["4 · Score, then log"]
    M["5 · Review and merge"]

    R --> A --> D --> B --> S --> M
    M -- "spine updated" --> R
```

Nothing becomes team strategy until it is written down and scored the same way as everything
else. To change how we work, edit the diagram above — it is plain Mermaid text, so open it as a
pull request and we argue about the diff.

**The loop:**

1. **Read first.** `README.md`, then `CLAUDE.md`, then any decision record touching your area.
2. **Decide in the open.** Changing strategy? Add a decision record as `proposed` *before* writing
   the code. Use [the template](docs/decisions/ADR-template.md).
3. **Build on a branch.** `git checkout -b yourname/short-topic`. One owner per module — see the
   ownership table below.
4. **Score it, then log it.** `python scripts/run_cv.py --model yours --note "what changed"`.
   Write up the run in `docs/experiments/` using [the template](docs/experiments/EXP-template.md).
   A claim without a leaderboard row is not a result.
5. **Open a pull request.** The template asks which decision you are acting under and what the
   score did. Review flips the decision to `accepted` or `rejected`, and updates the decision
   index below.

**Rules that are not negotiable:**

- Never report a number from your own metric code. Only `ires.scoring` counts.
- Never split without grouping on `cluster`.
- Never edit `Data/`, `Task/` or `Submission/scoring_leaflet.pdf`.
- **Never read the raw data into an AI agent's context** — no `cat`/`head` of the TSVs or of a
  benchmark CSV. Scripts may read the files; your chat transcript may not hold their rows. The
  sequences are Yuria-Pharm's and we were asked to check before redistributing them. Aggregates,
  statistics and plots are fine. `CLAUDE.md` states this in full.
- Never commit model checkpoints, generated features, or big intermediate files.
- An `accepted` decision binds you until a new record supersedes it.

### Who is doing what, right now

Priority order is [ADR-0006](decisions/ADR-0006-effort-allocation.md). Nobody starts a later item
while an earlier one is unfinished. No two rows touch the same files, so all four can run at once.

| Who | Task | Why it is theirs | Files |
|---|---|---|---|
| **Ivan** | Submission path hardened; **bonus specialists done** (EXP-006); waiting on the organizers' benchmark CSV | ADR-0006 items 1 and 3. The submission file cannot exist until they send it, so the path is proven instead | `scripts/predict.py`, `environment.yml`, `Submission/`, `src/ires/models/specialist.py` |
| **Marko** | **Myotubes, in depth** — ρ is 0.185 there against 0.49 in the other two | it is the weakest cell type and it drags blocks 1 and 2 together; breadth across model families has stopped paying | `src/ires/features/structure.py`, `src/ires/models/structure_specialists.py` |
| **Andrii** | **Within-active ranking for hepatocytes and myotubes** | blocks 2 and 3 are both starved by weak ρ, and it is now the only lever left on 33 points | `src/ires/features/` (coordinate with Marko), `src/ires/celltypes/` |
| **Stiven** | **The presentation, 15 pts** | highest value on the board, needs no code, and the six ADRs already contain the argument | slides only |

**Ivan:** bank the first submission with `two_stage`, not `two_stage_struct` — it is worse but has
no ViennaRNA dependency, so it cannot fail. Upgrade once Marko confirms live folding works. Then
review and merge `marko/structure-features`.

**Marko:** EXP-007 is merged and renumbered (the bonus took EXP-006). Two of the three tasks you
queued yourself are now closed, and not in your favour — read this before picking the next thing.

**Block 3 is closed, so skip the scale sweep I asked you for.** `R_hi` *is* the κ-predictor's own
RMSE, so predicting κ for everything lands exactly on the ceiling and scores exactly 0; shrinking
toward κ approaches 0 from below and can never pass it. Measured in
[EXP-006](docs/experiments/EXP-006-bonus-specialists.md): the lever is real — it nearly halves
myotube RMSE, 1.127 → 0.660 — and still earns nothing. Only within-active ρ can buy block 3.

**The block-1 classifier is also closed, by your own ablation.** `cb_clf_hs` reaches accuracy
`13.21 / 21`, the best we have seen, and gives back `4.4` on discrimination. One submitted number
per sequence and cell type has to serve all four blocks, so block-1 ranking and block-4 magnitudes
cannot be separated. That is a hard constraint of the scoring and you have demonstrated it. It
retires the idea rather than deferring it — good result, write it up as one.

So: **depth on myotubes, not breadth across model families.** ρ there is `0.185` against `0.49` in
both other cell types, and it *fell* in EXP-007. Myotubes is the only place where both block 1
(AUPRC `0.50`, the weakest) and block 2 are starved by the same gap, and the warm-up already found
the structural clue — myotube actives sit in a tight `618–820 nt` band against `327–949` overall,
which nothing in the feature set currently encodes directly. Length-conditioned or
band-relative structure features are the obvious attack.

Two reasons to stop widening the model search: your last two experiments returned `+1.57` and then
`+0.06` (`p = 0.54`), and the stage-2 candidate pool has grown from 8 to about 15, all compared on
the same out-of-fold predictions. The nested audit bounded that bias at `-0.19` with 8 candidates;
it grows with the count.

Two small asks: make `_gbm` warn once when it falls back off lightgbm instead of staying silent —
that silence cost me a bad verification today — and your EXP-005 item 3 (folding shuffled sequences
to test the hepatocyte delta) is still yours, behind myotubes.

**Andrii:** the bonus is done (EXP-006), so take the problem it exposed instead. Block 3 cannot be
bought with calibration — `R_hi` *is* the κ-predictor's RMSE, so shrinking toward κ approaches 0
points from below and never passes it. Blocks 2 and 3 are 33 points between them and both are gated
by the same quantity: **within-active Spearman ρ**, currently 0.20 myotubes, 0.48 T cells, 0.48
hepatocytes. Raising ρ is the only remaining lever on either. Myotubes is the weakest and
hepatocytes the most valuable (895 actives). Structure features are Marko's, so coordinate with him
and work the angles he is not: family-consensus alignment features, and ITAF expression descriptors
in `src/ires/celltypes/` — the one place ADR-0006 said not to start, which this finding reopens for
blocks 2 and 3 specifically, **not** for block 4.

**Stiven:** lead with the measured negative results — the dinucleotide-shuffle control landing at
exactly 0.500, the hepatocyte head being composition-only, performance holding on low-homology
sequences (the real screening regime), and nested selection showing our own 34.8 was really 34.4.
The brief explicitly rewards "an explicit list of limitations and failure modes", and measured ones
are rare.

### Module ownership

Claim a row before you start, so two agents never edit the same file.

| Area | Path | Owner |
|---|---|---|
| Scoring and validation | `src/ires/scoring.py`, `src/ires/validation.py` | — (change only via ADR) |
| Sequence and k-mer features | `src/ires/features/kmers.py` | Andrii |
| Two-stage model | `src/ires/models/two_stage.py` | Andrii |
| Structure features | `src/ires/features/structure.py` | **Marko** |
| Structure specialists | `src/ires/models/structure_specialists.py` | **Marko** |
| Submission and packaging | `scripts/predict.py`, `environment.yml` | **Ivan** |
| Homology / kNN analysis | `scripts/analyze_homology.py` | Ivan |
| Negative-set controls | `src/ires/external/negatives.py` | Ivan |
| Bonus specialist | `src/ires/models/specialist.py`, `scripts/train_bonus.py` | Ivan — **done** |
| Presentation | slides | **Stiven** |
| Cell-type descriptors | `src/ires/celltypes/` | **Andrii** — for blocks 2 and 3 only, not block 4 |
| External positives (IRESite, Rfam) | `src/ires/external/` | — **unsourced** |

---

## Status

| | |
|---|---|
| Score so far | **35.7 / 99** (75 automatic + 15 presentation + 9 bonus); realistic target ~59 |
| Bonus specialists | done — **1.84 / 3.59 / 3.54 of 9** for mtubes / tcell / hepa ([EXP-006](docs/experiments/EXP-006-bonus-specialists.md)); the organizers pick the cell type |
| Best out-of-fold score | **35.72 / 75** (`two_stage_struct_xgb`, [EXP-007](docs/experiments/EXP-007-xgboost-mae-stage2.md)), against 35.66 for `two_stage_struct`. The +0.06 is **not** a real gain: paired over folds, p = 0.54 |
| Measured-vs-reported | Marko's runs read 35.87 and 35.77; both are ~0.12 high because his machine and this one differ. Trust the repository's figure, and see the dependency note in `environment.yml` |
| Latest experiment | `two_stage_struct_cc` ([EXP-009](docs/experiments/EXP-009-cross-cell-and-negatives.md)): **35.89 / 75** (`36.52 ± 1.34` fold mean; `mtubes` AUPRC `0.5016 → 0.5164`, Acc `13.04`, Disc `15.82`); main task only |
| Open decisions | none — all seven accepted |
| What to work on next | [ADR-0006](docs/decisions/ADR-0006-effort-allocation.md): bank a submission, then the presentation, then the bonus |
| Clearest gap | myotube within-active ranking: stage 1 has no ordering signal there at all |
| Known blind spot | the hepatocyte head is reading composition only ([EXP-004](docs/experiments/EXP-004-negative-set-controls.md)) |
| Warm-up deliverable | done — [docs/warmup.md](docs/warmup.md), regenerate with `scripts/warmup_report.py` |
| Submission file | not produced |

Update this table in the same pull request that changes the thing it describes.

---

## Decision index

One row per strategic choice. `accepted` decisions are binding — contradict one and your pull
request gets rejected. To change an accepted decision, open a new one that supersedes it.

| # | Decision | Status | Owner | Choice in one line |
|---|---|---|---|---|
| [0001](docs/decisions/ADR-0001-validation-protocol.md) | Validation protocol | **accepted** | — | 5-fold CV grouped on `cluster`, scored only by `ires.scoring` |
| [0002](docs/decisions/ADR-0002-negative-set.md) | Negative set strategy | **accepted** | Ivan | train on MPRA inactives; external negatives only if composition-matched; shuffles are diagnostics |
| [0003](docs/decisions/ADR-0003-training-objective.md) | Training objective | **accepted** | Andris | two stages: detect on all rows, fit magnitude on actives only, logistic gate between them |
| [0004](docs/decisions/ADR-0004-calibration.md) | Calibration | **accepted** | Andris | one global scale; a per-cell scale breaks block 4 |
| [0005](docs/decisions/ADR-0005-homology-and-cell-type-heads.md) | Homology and cell-type heads | **accepted** | Ivan | keep the 5-mer kNN; no MMseqs2 until a learned feature beats it on myotubes; separate heads mandatory |
| [0006](docs/decisions/ADR-0006-effort-allocation.md) | Where we spend the remaining time | **accepted** | Ivan | submission first, then presentation (15 pts) and bonus (9 pts); block 3 is a mirage worth ~2 |
| [0007](docs/decisions/ADR-0007-reopen-adr0005-mtubes.md) | Reopen ADR-0005 on myotubes | **accepted** | Marko | learned stage 2 beat the 0.263 trigger; keep `knn_k5` in the ensemble, keep MMseqs2/BLAST deferred |

---

## The problem, in the terms the scoring uses

Circular RNA has no 5′ cap, so translation has to start at an IRES. IRES activity is set by
tertiary structure and by cell-type-specific ITAFs (PCBP2, PTBP1, La, hnRNP A1, DAP5), not by any
linear motif — single substitutions can destroy it, and the structural classes (picornaviral I–IV,
HCV-like, CrPV-like factor-independent, cellular) do not reduce to one model. That is the biology.
What we are actually optimising is this:

| Block | Points | Metric | What it rewards |
|---|---|---|---|
| 1. Accuracy | 21 | `7 · clip((AUPRC − π)/(1 − π), 0, 1)` per cell type | ranking actives above inactives |
| 2. Rank | 18 | `6 · clip(ρ, 0, 1)` per cell type, **true actives only** | ordering the actives correctly |
| 3. Magnitude | 15 | `5 · clip((R_hi − RMSE)/(R_hi − R_lo), 0, 1)`, **true actives only** | calibrated log2 values |
| 4. Discrimination | 21 | `21 · clip(mean ρ_Δ, 0, 1)` over the three cell-type pairs | cell-type **specificity**, not activity |
| 5. Presentation | 15 | 5 min: architecture, validation, limitations | — |

Four facts that follow from the formulas and should shape what you build:

1. **Blocks 2 and 3 are scored on true actives only.** A model fitted to minimise error over all
   1,686 sequences is being scored on the ~12–56 % of them that are active. Regression to the mean
   is not a small penalty here; it cost the baseline all 15 magnitude points.
2. **Block 4 is worth as much as block 1 and ignores activity entirely.** It scores the Spearman
   correlation of *differences* between cell types. A model that predicts one number per sequence
   and copies it across all three cell types scores 0 of 21, however good its biology.
3. **The cell types are not interchangeable.** Active fractions are π = 0.123 (mtubes), 0.178
   (tcell), 0.560 (hepa). Hepatocytes are a near-balanced problem; myotubes are a needle hunt.
   The same architecture will not be equally good at all three.
4. **`R_hi` is stricter than it looks.** It is the constant-predictor RMSE on the organizers'
   benchmark actives (0.4911 / 0.6976 / 0.3858), and it is *lower* than the same quantity on our
   training actives (0.661 / 0.768 / 0.435). Their benchmark actives are tighter than ours, so the
   magnitude block is harder than a local estimate suggests.

`κ` (0.8518 / 1.0658 / 0.6422) reproduces exactly as the mean log2 of the training actives, which
confirms our reading of the leaflet.

---

## Data

Organizer-provided, in `Data/` — **never edit these files, never commit anything derived from them
that is large**:

- `WinOmicsHack_YP_IRES_train.tsv` — 1,686 MPRA-measured sequences in **1,522 identity clusters**,
  300–1,000 nt. `rel_*` / `log2_*` / `active_*` per cell type; 1,598 measured in all three.
  `organism`, `family`, `taxonomy` are **inferred, not sourced** — treat as a hint, verify before
  relying on them.
- `Extension datasets/extension_rnaseq/` — bulk RNA-seq for the three cell types (13 samples,
  39,376 genes, raw counts, three GEO series). Optional. Normalise before comparing anything; the
  purpose is qualitative (which genes are on), and it is the obvious route to ITAF-expression
  descriptors for block 4.

Positives beyond the MPRA set (IRESite, Rfam, published MPRA) and the entire negative set are
**ours to assemble** — that is deliberately part of the task, and it is ADR-0002.

### The leakage trap

1,686 sequences, 1,522 clusters. Random splits put near-duplicates on both sides of the fold
boundary and inflate every number. **Always group by `cluster`.** `ires.validation` does this for
you; that is the whole reason it exists.

---

## Repository layout

```
README.md                      the spine: status, decisions, how to work here
CLAUDE.md                      the contract every AI agent reads first
docs/
  decisions/                   one strategic decision per file (ADR-NNNN)
  experiments/                 one scored run per file (EXP-NNN)
  results/leaderboard.csv      every scored run, appended — the comparison table
src/ires/
  data.py                      loading organizer files
  scoring.py                   the organizers' 75 points, implemented exactly
  validation.py                grouped CV, fixed seed
  baselines.py                 the bar a real model has to clear
  features/kmers.py            k-mers, handcrafted features, kNN homology transfer
  models/two_stage.py          the current model
  celltypes/ external/         empty, unclaimed
configs/blend_config.json      tuned per-cell blend parameters
scripts/
  predict.py                   the deliverable inference script
  run_cv.py                    score a model out of fold, append to leaderboard
tests/test_scoring.py          guards the scoring code
work/                          git-ignored: derived data, caches, drafts
Data/ Task/ Submission/        organizer-provided, read-only
"Extension datasets"/          organizer-provided RNA-seq, read-only
```

---

## Running it

```bash
conda env create -f environment.yml
conda activate ires-hack
```

Score a predictor out of fold (this is how you check anything):

```bash
python scripts/run_cv.py --model two_stage --note "what changed"
```

Models available to `--model`: `constant` and `length_gc` (baselines, EXP-001), `two_stage`
(EXP-002), `two_stage_cw` (current best, EXP-003).

Three analysis scripts back the accepted decisions, and should be re-run before reopening any of
them: `scripts/analyze_calibration.py` (ADR-0004), `scripts/analyze_homology.py` (ADR-0005) and
`scripts/analyze_negatives.py` (ADR-0002). `scripts/warmup_report.py` regenerates the warm-up.

### Submission-day runbook

`Submission/submission_template.csv` is an **empty shell** — 270 blank rows showing the shape to
match. It is not an input, and pointing `predict.py` at it fails with a message saying so. The real
benchmark CSV comes from the organizers.

When it arrives:

```bash
python scripts/predict.py --input <their-benchmark>.csv --output Submission/submission_Team.csv
```

That is the whole procedure. The script validates before it writes, and refuses to produce a file
that would be scored wrong:

- every ratio finite and strictly positive, no duplicate guids
- the same guids as the input, **in the same order** — we do not know whether the organizers join
  on guid or on position, so we preserve both
- exactly the template's five columns, in the template's order

It then prints the min, median and max of each column. Sanity-check those: every ratio coming out
above 1 is expected, not a bug — the calibration centres on `κ`, and the scorer defines "active"
from ground truth, never from our submitted value.

**Pick the model deliberately.** `--model` defaults to `two_stage`, which is pure Python and cannot
fail for want of a dependency. `two_stage_struct` scores higher but needs ViennaRNA installed to
fold sequences it has never seen. Bank a file with the safe model first, then upgrade it.


Check that the scoring code still behaves before you trust a number from it:

```bash
pytest
```

The seed is fixed at `20260101` in `src/ires/validation.py` and used for folds and every model.
`predict.py` validates its own output — finite, strictly positive ratios, no duplicate guids — and
fails rather than writing a file the organizers would reject.

---

## Deliverables

- [x] **Warm-up** (not scored): [docs/warmup.md](docs/warmup.md), generated by
      `scripts/warmup_report.py`. Composition table and distributions are done; the strategy
      paragraphs are ADR-0002. Structure distributions need `--structure` and ViennaRNA.
- [ ] **Main**: `submission_[Team].csv`, this repository, `environment.yml`, fixed seed,
      `scripts/predict.py`. **The submission file does not exist yet — until it does we score 0,
      not 34.2.** This outranks everything else; see ADR-0006.
- [ ] **Presentation** (15 pts): architecture, validation, explicit limitations and failure modes.
      Our best return per hour, and currently at zero.
- [ ] **Bonus** (up to 9 pts): single-cell-type specialist. Nearly free — the heads are already
      single-cell; only the blend parameters and the global scale need re-tuning without block 4.

### Known limitations

Keep this list honest and current — block 5 explicitly rewards it, and an examiner will find
anything we leave out.

- Trained on one MPRA assay in three cell types; generalisation to other cell types is untested.
- Activity in a linear bicistronic reporter is a poor predictor of activity in a circular context,
  which is the actual application.
- `organism` / `family` / `taxonomy` are inferred, so any taxonomy-aware feature inherits that error.
- 1,522 clusters is small for structure-aware models; fold-to-fold spread is ~1 point, so small
  gains are not gains.
- Block 3 scores 0.00 and is projected to reach only ~1.7 of 15 on the benchmark at today's
  within-active ρ. We should say this plainly rather than let an examiner find it.
- The blend parameters are tuned on out-of-fold predictions, which biases the headline by ~+0.4;
  the honest number is 34.4 ± 0.6.
- Homology is currently a 5-mer k-mer proxy, not a real alignment search. Measured as a deliberate
  choice, not an oversight (ADR-0005).
- We cannot measure the high-homology regime: grouped folds leave only 7 out-of-fold rows above
  0.90 similarity to their training fold. If the benchmark holds near-duplicates of training
  sequences, our estimate is conservative there.
- Stage 1 has no within-active ordering signal in myotubes at all (ρ ≈ −0.03). Detection there is
  easy and ranking is untouched.
- The hepatocyte head is reading composition: shuffling a true active while holding its
  composition fixed changes its predicted activity by 0.014 log2, against 0.71 and 0.83 for
  myotubes and T cells. Structure features should be expected to help two cell types of three.
- No external positives (IRESite, Rfam) were sourced. Training positives are MPRA actives only.
- The extension RNA-seq is 3–5 donors per cell type from three different series, raw counts — it
  supports "which ITAFs are on", not calibrated expression differences.

---

## Licence and data use

The task description, MPRA training data, benchmark template and scoring leaflet belong to
Yuria-Pharm (YP Biotech) or the corresponding rights holders, and are used here for educational
purposes only. Check with the organizers before redistributing them.
