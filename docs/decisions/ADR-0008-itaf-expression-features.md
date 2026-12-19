# ADR-0008 — Build ITAF expression features; reverse ADR-0006 on the extension dataset

- **Status:** accepted
- **Date:** 2026-12-19
- **Owner:** Ivan (build: Andrii)
- **Affects:** supersedes ADR-0006's "explicitly not doing" line on the RNA-seq extension
- **Evidence:** [EXP-008](../experiments/EXP-008-headroom.md),
  [EXP-010](../experiments/EXP-010-decomposed-architecture.md)

## Context

ADR-0006 listed, under *explicitly not doing*:

> ITAF descriptors from the RNA-seq extension (chases block 4 — the most appealing-looking work on
> the board and worth about 5 points).

Two measurements since then make that wrong on both counts.

**Block 4 is where the largest remaining prize is, not a saturated block.** EXP-008 found its
shortfall is almost entirely one pair — myotubes against T cells at ρ(Δlog2) 0.514, against 0.845
and 0.886 for the two hepatocyte pairs. Bringing that pair to what the others already manage is
worth **+2.89**, more than every other identified lever combined.

**And it is the one gap that cannot be closed by rearranging what we have.** EXP-010 built the
architecture the decomposition argument pointed to and it lost 2.6 points; blending rescued +0.16,
moving the target pair by +0.019 where +0.37 was needed. The diagnosis is structural:

> Every feature we have — k-mers, handcrafted, ViennaRNA structure, circular junction, kNN homology
> — is a function of the sequence alone. The same sequence hands all three heads an identical
> feature vector. The only thing distinguishing the myotube head from the T-cell head is labels that
> correlate at +0.744.

Asking for different answers from identical inputs under nearly identical supervision is not an
architecture problem. It is missing information.

## Options

| Option | For | Against |
|---|---|---|
| A. Keep ADR-0006 as written | no new data plumbing; the extension is a known time sink | leaves the largest reachable gain unreachable by construction |
| B. ITAF motif × cell-type expression interaction features | the first cell-type-specific inputs we would have; differs per cell type for the same sequence by construction; mechanistically what an IRES does | 13 RNA-seq samples is thin; motif sets are literature-derived and arguable |
| C. Chase block 4 with more sequence-only features | cheap, familiar | EXP-010 shows the ceiling; sequence-only cannot distinguish cell types |

## Decision

**Option B.** Build ITAF expression features in `src/ires/celltypes/`, owned by Andrii.

The feature is an interaction, one value per (sequence, cell type):

    f(i, c) = Σ_j  motif_count(ITAF j, sequence i) × expression(ITAF j, cell type c)

with per-ITAF terms kept separate rather than summed where the count allows. The extension supplies
the expression side directly: `counts_myotubes_GSE81965.tsv` (5 samples),
`counts_cd8_tcells_GSE245739.tsv` (5), `counts_hepatocytes_GSE146023.tsv` (3), with `gene_info.tsv`
for symbols and `sample_metadata.tsv` for the mapping.

Scope limits, which is where ADR-0006's caution was right even though its conclusion was not:

- **Normalise within cell type** (CPM or similar) and use *relative* expression across cell types,
  not absolute counts. Three to five samples per cell type cannot support anything finer.
- **Start with a small, named ITAF set** from the literature — PTBP1, PCBP1/2, hnRNP A1, ITAF45,
  La/SSB, eIF4G — whose motifs the pipeline already partly counts (`ptb_density`, `pcbp`,
  `hnrnp_density` in `structure.py`). Do not mine all 39,376 genes; that is the time sink.
- **Judge on the myotube/T-cell pair**, reported per pair, not on the total. A gain there can hide
  inside an unchanged total, and the hepatocyte pairs are already near their ceiling.
- **Do not touch block 1 ranking trades.** EXP-007 settled that one submitted number per sequence
  and cell type serves all four blocks.

## Consequences

- `src/ires/celltypes/` moves from "do not start" to Andrii's active lane. ADR-0006's priority
  order is otherwise unchanged: the presentation still outranks all of this.
- If the interaction features work at all, they also give the first honest answer to *why* an IRES
  is cell-type-specific, which is presentation material regardless of the points.
- Risk accepted: 13 samples across three cell types is thin, and a null result is a real
  possibility. EXP-010 establishes that the alternative is a ceiling we have already hit, so a
  well-measured null is still worth the attempt.

## How we will know if this was wrong

If ITAF interaction features move the myotube/T-cell ρ(Δlog2) by less than +0.05, the information is
not in 13 RNA-seq samples, and block 4 should be declared closed at ~15.7 for this competition.
Record that and stop — do not escalate to mining the full count matrix.
