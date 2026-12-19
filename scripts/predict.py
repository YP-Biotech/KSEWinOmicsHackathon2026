#!/usr/bin/env python3
"""The deliverable inference script.

Takes a submission-formatted CSV WITHOUT predictions and writes one WITH them:

    python scripts/predict.py --input Submission/benchmark.csv \\
                             --output Submission/submission_Team.csv

It trains on `Data/WinOmicsHack_YP_IRES_train.tsv` with a fixed seed, so the
same input gives the same output on any machine. Output is validated against
the submission rules before it is written -- the script fails loudly rather
than emitting a file the organizers would reject.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ires.baselines import BASELINES  # noqa: E402
from ires.data import load_benchmark, load_train  # noqa: E402
from ires.models import two_stage, two_stage_cw, two_stage_struct  # noqa: E402
from ires.models.specialist import SPECIALISTS  # noqa: E402
from ires.scoring import CELL_TYPES, validate_submission  # noqa: E402
from ires.validation import SEED  # noqa: E402

#: Add real models here as they land. The key is what `--model` takes; the
#: value is a `PredictFn` -- see `ires.validation.PredictFn`.
MODELS = (
    dict(BASELINES)
    | {
        "two_stage": two_stage,
        "two_stage_cw": two_stage_cw,
        "two_stage_struct": two_stage_struct,
    }
    #: Bonus task: one model per cell type, each trained on that cell type's
    #: MPRA data alone. Only `rel_<that cell>` is meaningful in the output --
    #: the other two columns are placeholders so the file stays submittable.
    | SPECIALISTS
)

DEFAULT_MODEL = "two_stage"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path,
                        help="submission-formatted CSV with guid and sequence")
    parser.add_argument("--output", required=True, type=Path,
                        help="where to write the completed submission")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS),
                        help=f"which predictor to run (default: {DEFAULT_MODEL})")
    parser.add_argument("--train", type=Path, default=None,
                        help="override the training TSV")
    args = parser.parse_args(argv)

    train = load_train(args.train) if args.train else load_train()
    benchmark = load_benchmark(args.input)
    print(f"seed {SEED} | model {args.model} | "
          f"train {len(train)} rows | benchmark {len(benchmark)} rows",
          file=sys.stderr)

    predictions = MODELS[args.model](train, benchmark)

    # Carry the sequence through and fix the column order the template uses.
    predictions = benchmark[["guid", "sequence"]].merge(predictions, on="guid", how="left")
    predictions = predictions[["guid", "sequence", *(f"rel_{c}" for c in CELL_TYPES)]]

    # Checked before writing, never after: a file that reaches the organizers
    # unvalidated is the one failure we cannot recover from.
    validate_submission(benchmark, predictions)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"wrote {len(predictions)} rows to {args.output}", file=sys.stderr)
    for cell in CELL_TYPES:
        column = predictions[f"rel_{cell}"]
        print(f"  rel_{cell}: min {column.min():.4f} median {column.median():.4f} "
              f"max {column.max():.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
