"""Negative-set construction and the controls that keep it honest (ADR-0002).

The trap this module exists to avoid: a classifier trained on IRESite positives
against random genomic negatives scores a high AUC and has learned GC content.
Any negative set drawn from a different source than the positives lets the model
separate *provenance* instead of IRES activity, and cross-validation cannot see
the mistake, because the shortcut generalises perfectly across folds.

The defence is a negative that is composition-matched **by construction**: a
dinucleotide-preserving shuffle of a positive sequence has the same length, the
same GC content and the same dinucleotide frequencies as the sequence it came
from, so nothing composition-level distinguishes them. Only higher-order
structure does.
"""

from __future__ import annotations

import numpy as np

BASES = "ACGT"


def dinucleotide_shuffle(sequence: str, rng: np.random.Generator, tries: int = 10) -> str:
    """Shuffle preserving exact dinucleotide counts (Altschul & Erikson 1985).

    The sequence is an Eulerian path through a graph whose vertices are
    nucleotides and whose edges are its dinucleotides. Any other Eulerian path
    through the same graph has identical dinucleotide composition. We get one
    by fixing, for each vertex, a last-edge that forms a tree rooted at the
    final nucleotide, then shuffling every other outgoing edge.

    Mononucleotide shuffling is NOT good enough as a control: it destroys
    dinucleotide bias, which differs sharply between genomic and viral
    sequence, so a model could separate real from shuffled on that alone.
    """
    if len(sequence) < 3:
        return sequence

    last = sequence[-1]
    edges: dict[str, list[str]] = {b: [] for b in BASES}
    for a, b in zip(sequence[:-1], sequence[1:]):
        if a in edges:
            edges[a].append(b)

    for _ in range(tries):
        candidate = {v: list(e) for v, e in edges.items() if e}
        last_edge: dict[str, str] = {}
        for vertex, outgoing in candidate.items():
            if vertex == last:
                continue
            pick = int(rng.integers(len(outgoing)))
            last_edge[vertex] = outgoing[pick]

        # The chosen last-edges must form a tree rooted at `last`: follow each
        # one home. Otherwise the walk can strand itself in a cycle.
        if all(_reaches(v, last, last_edge) for v in last_edge):
            for vertex, outgoing in candidate.items():
                if vertex in last_edge:
                    outgoing.remove(last_edge[vertex])
                rng.shuffle(outgoing)
                if vertex in last_edge:
                    outgoing.append(last_edge[vertex])
            return _walk(sequence[0], candidate, len(sequence))

    return sequence  # graph admits no alternative path; leave it alone


def _reaches(start: str, target: str, last_edge: dict[str, str]) -> bool:
    seen, node = set(), start
    while node != target:
        if node in seen or node not in last_edge:
            return False
        seen.add(node)
        node = last_edge[node]
    return True


def _walk(start: str, edges: dict[str, list[str]], length: int) -> str:
    out, node = [start], start
    cursor = {v: 0 for v in edges}
    while len(out) < length:
        outgoing = edges.get(node)
        if not outgoing or cursor[node] >= len(outgoing):
            break
        nxt = outgoing[cursor[node]]
        cursor[node] += 1
        out.append(nxt)
        node = nxt
    return "".join(out)


def mononucleotide_shuffle(sequence: str, rng: np.random.Generator) -> str:
    """Plain shuffle: preserves base composition only. The weaker control."""
    chars = list(sequence)
    rng.shuffle(chars)
    return "".join(chars)


def dinucleotide_counts(sequence: str) -> dict[str, int]:
    """All 16 dinucleotide counts, for verifying a shuffle preserved them."""
    counts = {a + b: 0 for a in BASES for b in BASES}
    for a, b in zip(sequence[:-1], sequence[1:]):
        key = a + b
        if key in counts:
            counts[key] += 1
    return counts


def shuffled_control(
    sequences: list[str], rng: np.random.Generator, kind: str = "dinucleotide"
) -> list[str]:
    """A negative for every input sequence, matched to it by construction."""
    shuffle = {
        "dinucleotide": dinucleotide_shuffle,
        "mononucleotide": lambda s, r: mononucleotide_shuffle(s, r),
    }[kind]
    return [shuffle(s, rng) for s in sequences]
