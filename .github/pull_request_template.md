## What this changes

<!-- One or two sentences. -->

## Decision this acts under

<!-- ADR-NNNN, with its status. If this changes strategy and there is no record yet, add one as
`proposed` before asking for review. If it only refactors or fixes, write "none — no strategy
change". -->

## Score

<!-- Required for anything that touches features, models or the target.
Run: python scripts/run_cv.py --model <name> --note "<what changed>" -->

| Block | Before | After |
|---|---|---|
| Accuracy / 21 | | |
| Rank / 18 | | |
| Magnitude / 15 | | |
| Discrimination / 21 | | |
| **Total / 75** | | |

Experiment record: `docs/experiments/EXP-NNN-….md`
Per-fold spread: <!-- a gain smaller than the spread is not a gain -->

## Checklist

- [ ] Scored with `ires.scoring` — no hand-rolled metric anywhere in the diff
- [ ] Split with `ires.validation.grouped_folds` — grouped on `cluster`
- [ ] Experiment written up in `docs/experiments/`, leaderboard row appended
- [ ] README status table and decision index updated if this changed either
- [ ] No files added under `Data/`, `Task/` or `Submission/` (organizer-provided)
- [ ] No checkpoints, feature matrices or other large artefacts committed
- [ ] Does not contradict an `accepted` decision (or supersedes it explicitly)
