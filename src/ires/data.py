"""Loading the organizer-provided files. `Data/` is read-only -- never edit it."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_TSV = REPO_ROOT / "Data" / "WinOmicsHack_YP_IRES_train.tsv"
SUBMISSION_TEMPLATE = REPO_ROOT / "Submission" / "submission_template.csv"


def load_train(path: Path | str = TRAIN_TSV) -> pd.DataFrame:
    """The MPRA training set, 1,686 rows."""
    return pd.read_csv(path, sep="\t")


VALID_BASES = set("ACGTUN")


def load_benchmark(path: Path | str) -> pd.DataFrame:
    """A submission-formatted CSV without predictions: `guid` and `sequence`.

    The organizers hand this over at scoring time; the template in
    `Submission/` has the same shape with empty rows.

    Fails loudly rather than cleverly. Every check here exists because the
    failure it catches would otherwise surface as an opaque error deep inside
    feature building, on the one day nobody has time to debug it.
    """
    frame = pd.read_csv(path)
    missing = {"guid", "sequence"} - set(frame.columns)
    if missing:
        raise ValueError(f"benchmark CSV missing column(s): {sorted(missing)}")

    usable = frame.dropna(subset=["guid", "sequence"]).reset_index(drop=True)
    if usable.empty:
        raise ValueError(
            f"{path} has no rows with both a guid and a sequence. "
            "`Submission/submission_template.csv` is an empty shell -- it is the "
            "shape to match, not an input. Point this at the benchmark CSV the "
            "organizers provide."
        )
    if usable["guid"].duplicated().any():
        dupes = usable.loc[usable["guid"].duplicated(), "guid"].unique()[:5]
        raise ValueError(f"benchmark has duplicate guids, e.g. {list(dupes)}")

    sequences = usable["sequence"].astype(str).str.upper()
    empty = int((sequences.str.len() == 0).sum())
    if empty:
        raise ValueError(f"benchmark has {empty} empty sequence(s)")
    odd = sequences[~sequences.apply(lambda s: set(s) <= VALID_BASES)]
    if len(odd):
        bad = sorted(set("".join(odd.iloc[:5])) - VALID_BASES)
        raise ValueError(
            f"{len(odd)} sequence(s) contain characters outside ACGTUN, e.g. {bad}"
        )

    # Normalise the alphabet before anything downstream sees it. `VALID_BASES`
    # accepts U, but every feature builder counts over ACGT: a U-containing
    # k-mer is silently skipped rather than counted, so an RNA-alphabet
    # benchmark validates cleanly, predicts, and writes a plausible-looking
    # submission whose ranking correlates only ~0.74 with the right one. Blocks
    # 1, 2 and 4 are all rank statistics, so that is most of the score, lost
    # with nothing raised. Case is normalised here for the same reason.
    normalised = sequences.str.replace("U", "T", regex=False)
    rna_rows = int((normalised != sequences).sum())
    if rna_rows:
        print(f"note: mapped U->T in {rna_rows} RNA-alphabet sequence(s) in {path}",
              file=sys.stderr)
    usable = usable.assign(sequence=normalised)

    dropped = len(frame) - len(usable)
    if dropped:
        print(f"note: ignored {dropped} blank row(s) in {path}", file=sys.stderr)
    return usable
