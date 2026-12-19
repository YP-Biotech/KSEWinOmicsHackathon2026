"""Sequence features + fold-safe homology transfer (no external binaries needed).

Written by Andris; see EXP-002. The kNN here stands in for a real homology
search (MMseqs2/BLAST) -- see ADR-0005.
"""
import numpy as np, pandas as pd
from itertools import product

BASES = "ACGT"


def kmer_matrix(seqs, k):
    idx = {"".join(p): i for i, p in enumerate(product(BASES, repeat=k))}
    X = np.zeros((len(seqs), len(idx)), np.float32)
    for r, s in enumerate(seqs):
        for i in range(len(s) - k + 1):
            j = idx.get(s[i:i + k])
            if j is not None:
                X[r, j] += 1.0
        X[r] /= max(len(s) - k + 1, 1)
    return X


def _longest_run(s, ch):
    best = cur = 0
    for c in s:
        cur = cur + 1 if c == ch else 0
        best = max(best, cur)
    return best


def handcrafted(seqs):
    rows = []
    for s in seqs:
        n = len(s)
        gc = (s.count("G") + s.count("C")) / n
        pyr = (s.count("C") + s.count("T")) / n
        rows.append([n, np.log(n), gc, pyr,
                     _longest_run(s, "T"), _longest_run(s, "C"), _longest_run(s, "A"),
                     s.count("ATG") / n, s.count("TTT") / n, s.count("CCC") / n,
                     max(len(x) for x in s.replace("A", " ").replace("G", " ").split()) if set(s) - {"A", "G"} else 0])
    return np.asarray(rows, np.float32)


def build_features(seqs, kmax=4):
    parts = [handcrafted(seqs)] + [kmer_matrix(seqs, k) for k in range(1, kmax + 1)]
    return np.hstack(parts).astype(np.float32)


def l2norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def knn_transfer(Xq, Xtr, ytr, k=5, power=8.0):
    """Weighted kNN on cosine similarity of 5-mer profiles.

    Stands in for an MMseqs2/BLAST nearest-neighbour taxonomy transfer; swap in
    a real homology search for the final pipeline. ytr may contain NaN.
    """
    S = l2norm(Xq) @ l2norm(Xtr).T
    order = np.argsort(-S, axis=1)[:, :k]
    out = np.full(len(Xq), np.nan)
    for i in range(len(Xq)):
        nb = order[i]
        w = np.clip(S[i, nb], 0, None) ** power
        yv = ytr[nb]
        ok = ~np.isnan(yv)
        if ok.sum() and w[ok].sum() > 0:
            out[i] = float(np.sum(w[ok] * yv[ok]) / np.sum(w[ok]))
    return out, S[np.arange(len(Xq)), order[:, 0]]
