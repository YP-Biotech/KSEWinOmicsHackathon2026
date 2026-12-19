"""Guards on the submission path (ADR-0006 item 1).

Every check here exists because its failure would surface on submission day,
which is the one day nobody has time to debug. The end-to-end test uses the
fast baseline deliberately: it proves the *path*, not the model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from ires.data import SUBMISSION_TEMPLATE, load_benchmark, load_train
from ires.scoring import CELL_TYPES, SubmissionError, validate_submission

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def benchmark(tmp_path_factory) -> Path:
    """A stand-in for the organizers' benchmark: real sequences, no labels."""
    rows = load_train().head(25)[["guid", "sequence"]]
    path = tmp_path_factory.mktemp("sub") / "benchmark.csv"
    rows.assign(rel_mtubes="", rel_tcell="", rel_hepa="").to_csv(path, index=False)
    return path


def test_the_empty_template_is_rejected_with_an_explanation() -> None:
    """Pointing at the template is the obvious mistake; it must say so."""
    with pytest.raises(ValueError, match="empty shell"):
        load_benchmark(SUBMISSION_TEMPLATE)


def test_benchmark_rejects_duplicate_guids(tmp_path: Path) -> None:
    path = tmp_path / "dupes.csv"
    pd.DataFrame({"guid": ["a", "a"], "sequence": ["ACGT", "ACGT"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate guids"):
        load_benchmark(path)


def test_benchmark_rejects_non_nucleotide_characters(tmp_path: Path) -> None:
    path = tmp_path / "junk.csv"
    pd.DataFrame({"guid": ["a"], "sequence": ["ACGTXZ"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="outside ACGTUN"):
        load_benchmark(path)


def test_blank_trailing_rows_are_tolerated(tmp_path: Path) -> None:
    """The template has 270 of them; a benchmark may arrive with a few."""
    path = tmp_path / "padded.csv"
    frame = pd.DataFrame({"guid": ["a", None], "sequence": ["ACGTACGT", None]})
    frame.to_csv(path, index=False)
    assert len(load_benchmark(path)) == 1


def _submission(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["guid", "sequence"]].copy()
    for cell in CELL_TYPES:
        out[f"rel_{cell}"] = 1.5
    return out


def test_validate_catches_reordering(benchmark: Path) -> None:
    """The organizers may join on position; a sorted file would be scored wrong."""
    # The training file is already guid-sorted, so sorting is a no-op here;
    # reverse it to get a genuinely different order with the same guid set.
    frame = load_benchmark(benchmark)
    reordered = _submission(frame).iloc[::-1].reset_index(drop=True)
    with pytest.raises(SubmissionError, match="order differs"):
        validate_submission(frame, reordered)


def test_validate_catches_dropped_rows(benchmark: Path) -> None:
    frame = load_benchmark(benchmark)
    with pytest.raises(SubmissionError, match="row count changed"):
        validate_submission(frame, _submission(frame).iloc[:-1])


def test_validate_catches_wrong_columns(benchmark: Path) -> None:
    frame = load_benchmark(benchmark)
    extra = _submission(frame).assign(notes="hello")
    with pytest.raises(SubmissionError, match="columns must be exactly"):
        validate_submission(frame, extra)


def test_end_to_end_produces_a_valid_submission(benchmark: Path, tmp_path: Path) -> None:
    """The whole path, with the fast baseline. Proves plumbing, not accuracy."""
    from predict import main

    out = tmp_path / "submission_Test.csv"
    assert main(["--input", str(benchmark), "--output", str(out), "--model", "length_gc"]) == 0

    written = pd.read_csv(out)
    source = load_benchmark(benchmark)
    validate_submission(source, written)
    assert list(written.columns) == ["guid", "sequence", *(f"rel_{c}" for c in CELL_TYPES)]
    assert len(written) == len(source)


def test_a_missing_booster_blocks_a_submission(benchmark: Path, tmp_path: Path) -> None:
    """The silent-fallback guard.

    `structure_specialists` substitutes HistGradientBoosting when lightgbm is
    absent and says nothing, so the file would be a different model from the
    one measured. It fooled a reviewer here once (EXP-007); now it refuses.
    """
    import predict

    out = tmp_path / "should_not_exist.csv"
    monkeypatched = predict.HAS_LGBM
    predict.HAS_LGBM = False
    try:
        code = predict.main(
            ["--input", str(benchmark), "--output", str(out), "--model", "two_stage_struct"]
        )
    finally:
        predict.HAS_LGBM = monkeypatched

    assert code == 2
    assert not out.exists(), "refused runs must not leave a half-written file"


def test_the_fallback_guard_spares_models_that_do_not_need_boosters(
    benchmark: Path, tmp_path: Path
) -> None:
    """length_gc is pure scikit-learn, so the guard must not block it."""
    import predict

    out = tmp_path / "baseline.csv"
    monkeypatched = predict.HAS_LGBM
    predict.HAS_LGBM = False
    try:
        code = predict.main(
            ["--input", str(benchmark), "--output", str(out), "--model", "length_gc"]
        )
    finally:
        predict.HAS_LGBM = monkeypatched

    assert code == 0 and out.exists()


# --- benchmark alphabet normalisation -------------------------------------
# Regression test. The organizers' benchmark may arrive in RNA alphabet; every
# feature builder counts over ACGT, so an unmapped U is skipped rather than
# counted and the submission is quietly wrong. Nothing raises, so only a test
# catches it.

def test_benchmark_rna_alphabet_is_normalised(tmp_path):
    import pandas as pd
    from ires.data import load_benchmark

    csv = tmp_path / "bench_rna.csv"
    pd.DataFrame({"guid": ["a", "b"],
                  "sequence": ["ACGUUUACGU", "GGCCUUAAGG"]}).to_csv(csv, index=False)

    loaded = load_benchmark(csv)
    assert loaded["sequence"].tolist() == ["ACGTTTACGT", "GGCCTTAAGG"]
    assert not loaded["sequence"].str.contains("U").any()


def test_benchmark_lowercase_is_normalised(tmp_path):
    import pandas as pd
    from ires.data import load_benchmark

    csv = tmp_path / "bench_lower.csv"
    pd.DataFrame({"guid": ["a"], "sequence": ["acgtacgt"]}).to_csv(csv, index=False)
    assert load_benchmark(csv)["sequence"].tolist() == ["ACGTACGT"]


def test_benchmark_dna_is_unchanged(tmp_path):
    import pandas as pd
    from ires.data import load_benchmark

    csv = tmp_path / "bench_dna.csv"
    seqs = ["ACGTACGTAC", "TTTTGGGGCC"]
    pd.DataFrame({"guid": ["a", "b"], "sequence": seqs}).to_csv(csv, index=False)
    assert load_benchmark(csv)["sequence"].tolist() == seqs
