"""Guards on the dinucleotide shuffle (ADR-0002).

The shuffle is only a valid control if it preserves dinucleotide composition
exactly. If it does not, "real vs shuffled" becomes separable on composition
and the control proves nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from ires.external.negatives import (
    dinucleotide_counts,
    dinucleotide_shuffle,
    mononucleotide_shuffle,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def sequences(rng: np.random.Generator) -> list[str]:
    """Synthetic sequences with deliberately skewed dinucleotide bias."""
    out = []
    for _ in range(40):
        n = int(rng.integers(300, 1000))
        weights = rng.dirichlet(np.ones(4) * 0.6)
        out.append("".join(rng.choice(list("ACGT"), size=n, p=weights)))
    return out


def test_shuffle_preserves_dinucleotide_counts(sequences, rng) -> None:
    for seq in sequences:
        shuffled = dinucleotide_shuffle(seq, rng)
        assert len(shuffled) == len(seq)
        assert dinucleotide_counts(shuffled) == dinucleotide_counts(seq)


def test_shuffle_preserves_ends_and_base_counts(sequences, rng) -> None:
    for seq in sequences:
        shuffled = dinucleotide_shuffle(seq, rng)
        assert shuffled[0] == seq[0] and shuffled[-1] == seq[-1]
        for base in "ACGT":
            assert shuffled.count(base) == seq.count(base)


def test_shuffle_actually_rearranges(sequences, rng) -> None:
    """A shuffle that returns its input would make the control vacuous."""
    changed = sum(dinucleotide_shuffle(s, rng) != s for s in sequences)
    assert changed >= len(sequences) - 2


def test_mononucleotide_shuffle_does_not_preserve_dinucleotides(sequences, rng) -> None:
    """Why we do not use the weaker control: it is separable on composition."""
    differing = sum(
        dinucleotide_counts(mononucleotide_shuffle(s, rng)) != dinucleotide_counts(s)
        for s in sequences
    )
    assert differing >= len(sequences) - 2


def test_short_sequences_are_returned_unchanged(rng) -> None:
    assert dinucleotide_shuffle("AT", rng) == "AT"
