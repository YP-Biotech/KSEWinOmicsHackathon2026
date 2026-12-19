"""RNA secondary structure, Boltzmann ensemble, and ITAF motif features.

Uses ViennaRNA (`RNA`) to compute 61 biologically grounded features per RNA
sequence (DNA alphabet input is converted `T -> U` automatically):

- Minimum free energy (MFE), ensemble free energy (EFE), `MFE - EFE`
- Boltzmann MFE frequency and centroid distance (rigid fold vs competing folds)
- Base-pairing probability summary stats & positional Shannon entropy
- Domain topology: stem/hairpin density, nesting depth, pair spans, 5-bin
  regional profiles, 5'/3' accessibility
- Structure x sequence motifs: GNRA and UNCG tetraloops inside predicted
  hairpin loops, polypyrimidine tracts (PTBP1), PCBP2 (`C{3,}`), hnRNP A1
  (`UAGG`), and 3' `AUG` spacing and unpaired accessibility

Precomputed features are cached in `work/structure_features.csv` (git-ignored)
so cross-validation runs in seconds without refolding.
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_PATH = Path(__file__).resolve().parents[3] / "work" / "structure_features.csv"

STRUCTURE_COLUMNS: list[str] = [
    "mfe", "mfe_per_nt", "efe", "efe_per_nt", "mfe_minus_efe", "mfe_minus_efe_per_nt",
    "log10_mfe_freq", "cent_dist_norm",
    "pair_frac", "p_paired_mean", "p_paired_std",
    "ent_mean", "ent_std", "ent_q90",
    "n_stems", "stem_density", "max_stem", "mean_stem",
    "n_hairpins", "hairpin_density", "max_loop", "max_depth",
    "span_mean_norm", "span_max_norm",
    "n_gnra_loop", "n_uncg_loop", "gnra_seq_density",
    *[f"bin_pf_{i}" for i in range(5)],
    *[f"bin_ent_{i}" for i in range(5)],
    *[f"bin_pp_{i}" for i in range(5)],
    "bin_pf_std", "bin_pf_range", "bin_ent_std",
    "longest_py", "n_py8", "py8_density", "n_pcbp", "pcbp_density",
    "n_ptb", "ptb_density", "n_hnrnp", "hnrnp_density",
    "n_aug", "aug_density", "dist_last_aug_norm", "last_aug_unpaired",
    "three_prime_u", "unpaired_5p100", "unpaired_3p100",
]


def _pair_table(ss: str) -> tuple[list[int], list[int], int]:
    stack: list[int] = []
    pairs = [-1] * len(ss)
    spans: list[int] = []
    depth = 0
    max_depth = 0
    for i, ch in enumerate(ss):
        if ch == "(":
            stack.append(i)
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif ch == ")" and stack:
            j = stack.pop()
            pairs[i] = j
            pairs[j] = i
            spans.append(i - j)
            depth -= 1
    return pairs, spans, max_depth


def _featurize_one(rna: str) -> list[float]:
    import RNA  # local import so cached runs do not require ViennaRNA

    rna = rna.upper().replace("T", "U")
    length = len(rna)
    ss, mfe = RNA.fold(rna)
    pairs, spans, max_depth = _pair_table(ss)
    paired_arr = np.fromiter(
        (1.0 if p >= 0 else 0.0 for p in pairs), dtype=np.float32, count=length
    )
    pair_frac = float(paired_arr.mean())

    stem_runs = [len(m.group(0)) for m in re.finditer(r"\({3,}|\){3,}", ss)]
    n_stems = len(stem_runs) / 2.0
    max_stem = max(stem_runs) if stem_runs else 0
    mean_stem = float(np.mean(stem_runs)) if stem_runs else 0.0

    hairpins = list(re.finditer(r"\(\.{3,12}\)", ss))
    n_hairpins = len(hairpins)
    loop_runs = [len(m.group(0)) for m in re.finditer(r"\.+", ss)]
    max_loop = max(loop_runs) if loop_runs else 0

    n_gnra_loop = 0
    n_uncg_loop = 0
    for match in hairpins:
        loop_seq = rna[match.start() + 1 : match.end() - 1]
        if len(loop_seq) == 4:
            if loop_seq[0] == "G" and loop_seq[2] in "AG" and loop_seq[3] == "A":
                n_gnra_loop += 1
            if loop_seq[0] == "U" and loop_seq[2:] == "CG":
                n_uncg_loop += 1

    fc = RNA.fold_compound(rna)
    fc.exp_params_rescale(mfe)
    _, efe = fc.pf()
    _, cent_dist = fc.centroid()
    mfe_freq = float(np.clip(fc.pr_structure(ss), 1e-30, 1.0))

    bpp = np.array(fc.bpp(), dtype=np.float64)[1 : length + 1, 1 : length + 1]
    bpp_sym = bpp + bpp.T
    p_paired = np.clip(bpp_sym.sum(axis=1), 0.0, 1.0)
    p_unpaired = np.clip(1.0 - p_paired, 1e-12, 1.0)
    bpp_nz = np.where(bpp_sym > 1e-12, bpp_sym, 1.0)
    ent = -(
        np.where(bpp_sym > 1e-12, bpp_sym * np.log2(bpp_nz), 0.0).sum(axis=1)
        + p_unpaired * np.log2(p_unpaired)
    )

    edges = np.linspace(0, length, 6, dtype=int)
    bin_pf = [float(paired_arr[edges[k] : edges[k + 1]].mean()) for k in range(5)]
    bin_ent = [float(ent[edges[k] : edges[k + 1]].mean()) for k in range(5)]
    bin_pp = [float(p_paired[edges[k] : edges[k + 1]].mean()) for k in range(5)]

    py_runs = [len(m.group(0)) for m in re.finditer(r"[CU]+", rna)]
    longest_py = max(py_runs) if py_runs else 0
    n_py8 = sum(1 for r in py_runs if r >= 8)
    n_pcbp = len(re.findall(r"C{3,}", rna))
    n_ptb = len(re.findall(r"(?=CUUU|UCUU|UUCU|CUCU)", rna))
    n_hnrnp = len(re.findall(r"UAGG", rna))
    n_gnra_seq = len(re.findall(r"G[ACGU][AG]A", rna))

    augs = [m.start() for m in re.finditer(r"AUG", rna)]
    n_aug = len(augs)
    dist_last_aug = (length - augs[-1]) if augs else length
    last_aug_unpaired = (
        float(1.0 - p_paired[augs[-1] : augs[-1] + 3].mean()) if augs else 0.0
    )
    three_prime_u = rna[-50:].count("U") / min(50, length)
    unpaired_5p100 = float(1.0 - p_paired[: min(100, length)].mean())
    unpaired_3p100 = float(1.0 - p_paired[max(0, length - 100) :].mean())

    return [
        mfe, mfe / length, efe, efe / length, mfe - efe, (mfe - efe) / length,
        float(np.log10(mfe_freq)), cent_dist / length,
        pair_frac, float(p_paired.mean()), float(p_paired.std()),
        float(ent.mean()), float(ent.std()), float(np.quantile(ent, 0.9)),
        n_stems, n_stems / length, max_stem, mean_stem,
        n_hairpins, n_hairpins / length, max_loop, max_depth,
        float(np.mean(spans)) / length if spans else 0.0,
        float(np.max(spans)) / length if spans else 0.0,
        n_gnra_loop, n_uncg_loop, n_gnra_seq / length,
        *bin_pf, *bin_ent, *bin_pp,
        float(np.std(bin_pf)), float(np.max(bin_pf) - np.min(bin_pf)),
        float(np.std(bin_ent)),
        longest_py, n_py8, n_py8 / length, n_pcbp, n_pcbp / length,
        n_ptb, n_ptb / length, n_hnrnp, n_hnrnp / length,
        n_aug, n_aug / length, dist_last_aug / length, last_aug_unpaired,
        three_prime_u, unpaired_5p100, unpaired_3p100,
    ]


def compute_structure_features(
    guids: list[str],
    sequences: list[str],
    *,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Fold sequences with ViennaRNA in parallel and return a DataFrame keyed by `guid`."""
    rna_seqs = [s.upper().replace("T", "U") for s in sequences]
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        rows = list(executor.map(_featurize_one, rna_seqs, chunksize=8))
    frame = pd.DataFrame(rows, columns=STRUCTURE_COLUMNS, dtype=np.float32)
    frame.insert(0, "guid", [str(g) for g in guids])
    return frame


def load_structure_features(
    df: pd.DataFrame,
    *,
    cache_path: Path | str = CACHE_PATH,
    compute_missing: bool = True,
) -> np.ndarray:
    """Return `(len(df), 61)` float32 structure features aligned to `df['guid']`.

    Uses `work/structure_features.csv` when present so CV avoids refolding.
    """
    cache_path = Path(cache_path)
    guids = df["guid"].astype(str).tolist()
    cached = pd.read_csv(cache_path) if cache_path.exists() else None

    if cached is not None:
        cached["guid"] = cached["guid"].astype(str)
        cached = cached.drop_duplicates(subset="guid").set_index("guid")
        missing = [g for g in guids if g not in cached.index]
        if not missing:
            return cached.loc[guids, STRUCTURE_COLUMNS].to_numpy(dtype=np.float32)
        if not compute_missing:
            raise KeyError(
                f"{len(missing)} guid(s) missing from structure cache {cache_path}"
            )
        seq_map = dict(zip(guids, df["sequence"].astype(str).tolist()))
        extra = compute_structure_features(missing, [seq_map[g] for g in missing])
        combined = pd.concat([cached.reset_index(), extra], ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(cache_path, index=False)
        return (
            combined.set_index("guid")
            .loc[guids, STRUCTURE_COLUMNS]
            .to_numpy(dtype=np.float32)
        )

    if not compute_missing:
        raise FileNotFoundError(f"Structure cache not found: {cache_path}")
    frame = compute_structure_features(guids, df["sequence"].astype(str).tolist())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache_path, index=False)
    return frame[STRUCTURE_COLUMNS].to_numpy(dtype=np.float32)
