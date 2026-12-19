"""Loading the organizer-provided files. `Data/` is read-only -- never edit it."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_TSV = REPO_ROOT / "Data" / "WinOmicsHack_YP_IRES_train.tsv"
SUBMISSION_TEMPLATE = REPO_ROOT / "Submission" / "submission_template.csv"


def load_train(path: Path | str = TRAIN_TSV) -> pd.DataFrame:
    """The MPRA training set, 1,686 rows."""
    return pd.read_csv(path, sep="\t")


def load_benchmark(path: Path | str) -> pd.DataFrame:
    """A submission-formatted CSV without predictions: `guid` and `sequence`.

    The organizers hand this over at scoring time; the template in
    `Submission/` has the same shape with empty rows.
    """
    frame = pd.read_csv(path)
    missing = {"guid", "sequence"} - set(frame.columns)
    if missing:
        raise ValueError(f"benchmark CSV missing column(s): {sorted(missing)}")
    return frame.dropna(subset=["guid", "sequence"]).reset_index(drop=True)
