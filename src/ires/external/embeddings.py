"""Frozen RNA language-model embeddings as stage-2 features (EXP-012 item 1).

Extraction runs elsewhere -- `huggingface.co` is not reachable from the agent
sandbox, so the notebook in `docs/` produces a `.npz` on Colab and we join it
here. Nothing in the `.npz` is derived from labels; it is a function of the
sequence alone, so there is no leakage path through it.

Lives in `external/` rather than `features/`: that package is Andrii's.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BLOCKS = ("mean", "max", "cls", "bin0", "bin1", "bin2", "bin3")


def load_embeddings(
    path: Path | str,
    guids: pd.Series | np.ndarray,
    *,
    blocks: tuple[str, ...] = ("mean", "max"),
) -> np.ndarray:
    """Return the embedding matrix aligned to `guids`, restricted to `blocks`.

    Fails loudly on a guid mismatch: a silent reindex would quietly feed the
    model another sequence's representation, which no score would reveal.
    """
    bundle = np.load(Path(path), allow_pickle=False)
    emb_guid = bundle["guid"].astype(str)
    X = bundle["X"].astype(np.float32)
    block = bundle["block"].astype(str)

    unknown = set(blocks) - set(block)
    if unknown:
        raise ValueError(f"requested block(s) {sorted(unknown)} not in {path}; "
                         f"available: {sorted(set(block))}")
    columns = np.isin(block, list(blocks))

    wanted = pd.Index(np.asarray(guids).astype(str))
    lookup = pd.Index(emb_guid)
    missing = wanted.difference(lookup)
    if len(missing):
        raise ValueError(
            f"{len(missing)} guid(s) have no embedding, e.g. {list(missing[:3])}. "
            "Re-run the extraction notebook over the same file."
        )
    return X[lookup.get_indexer(wanted)][:, columns]


def random_control(n_rows: int, n_cols: int, seed: int = 0) -> np.ndarray:
    """Negative control: embeddings with the same shape and no information.

    If wiring in real embeddings gains about what this gains, the gain is the
    wiring, not the representation.
    """
    return np.random.default_rng(seed).normal(size=(n_rows, n_cols)).astype(np.float32)


def reduce_dims(train: np.ndarray, test: np.ndarray, n_components: int = 64):
    """PCA fitted on the training fold only. 1,280-4,480 raw dims against ~1,350
    training rows is a bad ratio for a tree model; this is fitted per fold so it
    cannot see held-out sequences."""
    from sklearn.decomposition import PCA

    k = min(n_components, train.shape[0], train.shape[1])
    pca = PCA(n_components=k, random_state=0).fit(train)
    return pca.transform(train).astype(np.float32), pca.transform(test).astype(np.float32)
