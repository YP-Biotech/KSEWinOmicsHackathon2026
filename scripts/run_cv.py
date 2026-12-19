#!/usr/bin/env python3
"""Score a predictor out of fold and append the result to the leaderboard.

    python scripts/run_cv.py --model length_gc --note "composition only"

Run this before you claim a model is better than another one. Without
`--no-log` it appends a row to `docs/results/leaderboard.csv`, which is how the
team compares work done by different people on different days.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.data import load_train  # noqa: E402
from ires.validation import N_SPLITS, SEED, cross_validate  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import MODELS  # noqa: E402

LEADERBOARD = Path(__file__).resolve().parents[1] / "docs" / "results" / "leaderboard.csv"
FIELDS = [
    "date", "model", "commit", "total", "discrimination",
    "auprc_mtubes", "auprc_tcell", "auprc_hepa",
    "rho_mtubes", "rho_tcell", "rho_hepa",
    "rmse_mtubes", "rmse_tcell", "rmse_hepa",
    "folds", "seed", "note",
]


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--note", default="", help="one line: what changed")
    parser.add_argument("--folds", type=int, default=N_SPLITS)
    parser.add_argument("--no-log", action="store_true",
                        help="print the score without touching the leaderboard")
    args = parser.parse_args(argv)

    data = load_train()
    pooled, _ = cross_validate(data, MODELS[args.model], n_splits=args.folds)

    if args.no_log:
        return 0

    row = {
        "date": date.today().isoformat(),
        "model": args.model,
        "commit": _commit(),
        "folds": args.folds,
        "seed": SEED,
        "note": args.note,
    } | {k: round(v, 4) for k, v in pooled.as_row().items()}

    LEADERBOARD.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LEADERBOARD.exists()
    with LEADERBOARD.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in FIELDS})
    print(f"\nappended to {LEADERBOARD.relative_to(LEADERBOARD.parents[2])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
