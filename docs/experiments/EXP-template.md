# EXP-NNN — <short title>

- **Date:** YYYY-MM-DD
- **Author:** <who ran it>
- **Commit:** <short sha>
- **Under decision:** ADR-NNNN
- **Command:** `python scripts/run_cv.py --model <name> --note "<note>"`

## Hypothesis

One sentence, falsifiable. "Adding X should raise block N because Y."

## Setup

What changed relative to the previous run. Features, model, target, anything non-default.

## Result

| Block | Points | Previous |
|---|---|---|
| Accuracy | / 21 | |
| Rank | / 18 | |
| Magnitude | / 15 | |
| Discrimination | / 21 | |
| **Total** | **/ 75** | |

Per-fold totals: … (spread matters — a gain smaller than the spread is not a gain.)

## Verdict

Confirmed / refuted / inconclusive, and what it means for the decision this ran under. If it
failed, say so and leave this file in place — that is what stops the next person repeating it.

## What to try next

One or two specific follow-ups, or "nothing — this line is exhausted".
