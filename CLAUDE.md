# Contract for AI agents working in this repository

Claude Code reads this file automatically at the start of every session here, so it reaches every
teammate's agent without anyone remembering to paste anything. Treat it as binding.

Several people are working on this repository at once, each through their own agent, each seeing
only their own conversation. You cannot see what the others have decided — except through the files
named below. So read them, and write to them.

## Before you do anything

1. Read [`README.md`](README.md) — the status table and the decision index.
2. Read any record in [`docs/decisions/`](docs/decisions/) that touches what you are about to
   change. A record with status `accepted` is binding on you.
3. Check the module ownership table in the README. If someone owns the file you were about to
   edit, say so and propose a different approach instead of editing it.

## Rules

**Decisions get written down before code gets written.** If the task changes strategy — a new
feature family, a different model class, how negatives are built, what the target is — add a record
to `docs/decisions/` with status `proposed` using `docs/decisions/ADR-template.md`, and say in your
reply that you did. Do not quietly contradict an `accepted` record. To change one, open a new
record that supersedes it and explain why.

**One number decides everything, and you do not get to compute it yourself.** Score only with
`ires.scoring.score`, split only with `ires.validation.grouped_folds`. Never write a second AUPRC,
Spearman or RMSE. Never use a random split — the 1,686 sequences fall into 1,522 identity clusters
and a random split leaks near-duplicates across the fold boundary. If you think the scoring code is
wrong, open a decision record; do not fork it.

**A claim needs a run behind it.** Before you tell the user a model is better, run
`python scripts/run_cv.py --model <name> --note "<what changed>"` and write the run up in
`docs/experiments/` from `docs/experiments/EXP-template.md`. "This should improve the structure
signal" is not a result. An out-of-fold total is.

**Report what the score actually did.** If a change made the score worse, say so plainly and leave
the experiment record in place with the negative result. A failed idea that is written down is
worth more to this team than a silent revert — it stops the next agent trying it again.

**Never read the dataset into your own context.** Do not `cat`, `head`, `Read`, open in a notebook
cell that prints, or otherwise pull rows of `Data/WinOmicsHack_YP_IRES_train.tsv`, the extension
count matrices, or any benchmark CSV into your conversation. The sequences and measurements are
Yuria-Pharm's, and the licence asks us to check before redistributing them — pasting them into an AI
session sends them to a third party, which is a redistribution nobody cleared.

This does **not** stop you working. The line is between code reading the file and *you* reading it:

- Write and run scripts that load the data. `pd.read_csv` is fine; `head -5 Data/*.tsv` is not.
- Print and discuss aggregates freely — row counts, class balance, correlations, distributions,
  feature importances, scores. Those are facts about the data, not the data.
- Take the column schema from the README table rather than from the file's header line.
- Have scripts write plots and summary tables to `work/`, then read the summary, not the rows.

If you genuinely cannot debug without seeing one sequence, say so and ask Ivan first. Do not decide
on your own that your case is the exception.

**Read-only paths.** Never edit, move or rewrite anything in `Data/`, `Task/`,
`BonusTaskDescription.md`, or `Submission/scoring_leaflet.pdf` and
`Submission/submission_template.csv`. They are the organizers' files, and they update them -- pull
`upstream/main` before trusting your memory of what a task asks for. Derived data goes in `work/` (git-ignored), never next to the originals.

**Do not commit** model checkpoints, generated feature matrices, `.venv/`, or anything above a few
hundred KB. If a step takes minutes to recompute, cache it in `work/` and say how to regenerate it.

## Facts worth knowing before you propose anything

These follow from the scoring formulas and are easy to get wrong:

- Blocks 2 and 3 (33 of 75 points) are scored **on true actives only**. A model fitted to minimise
  error across all sequences regresses to the mean and scores 0 on magnitude. The composition
  baseline does exactly this — see EXP-001.
- Block 4 (21 points, as much as block 1) scores cell-type **differences**. Predict one number per
  sequence and copy it across the three cell types and you score 0 there, no matter how good the
  model is otherwise.
- Active fractions differ a lot between cell types: 0.123 mtubes, 0.178 tcell, 0.560 hepa. One
  architecture will not suit all three equally.
- `organism`, `family` and `taxonomy` in the training TSV are **inferred, not sourced**. Verify
  before building a feature on them.
- Predictions are ratios: finite and strictly positive. Every score is computed on their log2.
- A **global** multiplicative scale on log2 predictions changes **only block 3**. Blocks 1, 2 and 4
  are exactly invariant to it, because all three are rank statistics and block 4's Δlog2 scales
  uniformly. So the global scale can be tuned against block 3 alone, with nothing else at stake.
  **Per-cell** scales are not invariant — they change Δlog2 non-uniformly and cost 2.28 on block 4
  (ADR-0004). Do not confuse the two.

## Style

- Python, typed where it helps. Comments explain *why*, not *what*.
- Keep shared code in `src/ires/`, not in notebooks. A notebook that produced a result should be
  reducible to a function someone else can call.
- Small pull requests against a named decision, not large ones that do five things.
