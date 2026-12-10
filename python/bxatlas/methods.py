"""One-pass analyses on an atlas, run against the stored counts.

Each function takes an `Atlas`, dense cell indices and plain parameters, and
returns polars frames (plus a scipy matrix where the result is a matrix). The
numerics are bixverse's; bxatlas picks the reader and the gene space so that a
gene an experiment did not measure never counts as a zero:

- `mann_whitney` tests only genes every experiment behind either group
  measured, and computes the FDR over those.
- `aucell` and `hvg` work per experiment on the genes it measured.
- `pseudobulk` never pools cells across experiments; join its result with
  `Atlas.presence` to tell "not measured" from zero.

For anything that reads the data more than once (PCA, kNN, clustering),
`materialise` the cells and run bixverse on the local store instead.
"""

import warnings
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import polars as pl
import scipy.sparse as sp
from beartype import beartype

from . import ENSEMBL_VERSION, Atlas

__all__ = ["aucell", "hvg", "mann_whitney", "pseudobulk"]

Cells = np.ndarray | list[int] | range | pl.Series

###########
# Helpers #
###########


@beartype
def _cells(cells: Cells) -> np.ndarray:
    """Dense cell indices as a contiguous `int64` array."""
    if isinstance(cells, pl.Series):
        cells = cells.to_numpy()
    return np.ascontiguousarray(cells, dtype=np.int64)


#############
# Functions #
#############


@beartype
def mann_whitney(
    atlas: Atlas,
    cells_1: Cells,
    cells_2: Cells,
    *,
    min_proportion: float = 0.05,
    alternative: Literal["twosided", "greater", "less"] = "twosided",
) -> pl.DataFrame:
    """Mann-Whitney DGE between two groups of cells, on log-CPM.

    Runs over the union genes, then keeps a gene only if every experiment
    holding a cell of either group measured it, and only if at least
    `min_proportion` of the cells of one group express it. The FDR
    (Benjamini-Hochberg) is computed over the genes kept.

    Args:
        atlas: The atlas.
        cells_1: Dense cell indices of group 1.
        cells_2: Dense cell indices of group 2.
        min_proportion: Minimum proportion of expressing cells in either group.
        alternative: Test alternative, for group 1 against group 2.

    Returns:
        One row per kept gene: `gene_idx` (union), `gene_id`, `lfc` (mean
        log-CPM of group 1 minus group 2), `auroc`, `prop1`, `prop2`,
        `z_score`, `p_value`, `fdr`. In union gene order.

    Raises:
        ValueError: If a group is empty or a cell is out of range.
    """
    res = atlas._inner.mann_whitney(
        _cells(cells_1), _cells(cells_2), min_proportion, alternative
    )
    kept = np.flatnonzero(res["genes_to_keep"])
    return pl.DataFrame(
        {
            "gene_idx": kept.astype(np.uint32),
            "gene_id": atlas.genes["gene_id"].gather(kept),
            "lfc": res["lfc"],
            "auroc": res["auroc"],
            "prop1": res["prop1"],
            "prop2": res["prop2"],
            "z_score": res["z_scores"],
            "p_value": res["p_values"],
            "fdr": res["fdr"],
        }
    )


@beartype
def aucell(
    atlas: Atlas,
    gene_sets: Mapping[str, Sequence[str]],
    cells: Cells,
    *,
    auc_type: Literal["recovery", "mannwhitney", "ap"] = "recovery",
    max_rank: int | None = None,
) -> pl.DataFrame:
    """AUCell scores per cell and gene set.

    Every cell is ranked among the genes its own experiment measured, and each
    set is cut down to the genes that experiment measured. Scores are not
    standardised.

    Args:
        atlas: The atlas.
        gene_sets: Set name to gene ids (unversioned Ensembl ids; versions are
            stripped). Ids not in the atlas are dropped with a warning.
        cells: Dense cell indices, in output row order.
        auc_type: `"recovery"` is the AUCell recovery-curve AUC (Aibar et al.,
            Nat Methods, 2017), `"mannwhitney"` the rank-sum AUC over the full
            ranking, `"ap"` the average precision.
        max_rank: Rank cutoff for `"recovery"`, `None` for 5 % of each
            experiment's genes.

    Returns:
        `cell` then one `float32` column per set. `NaN` where a set has no gene
        measured by the cell's experiment.

    Raises:
        ValueError: If a set has no gene in the atlas, or a cell is out of
            range.
    """
    known = atlas.genes["gene_id"]
    sets = []
    for name, ids in gene_sets.items():
        ids = pl.Series(list(ids), dtype=pl.String).str.replace(ENSEMBL_VERSION, "${1}")
        hit = ids.is_in(known.implode())
        if not hit.any():
            raise ValueError(f"gene set '{name}': no gene in the atlas")
        if not hit.all():
            warnings.warn(
                f"gene set '{name}': {(~hit).sum()} of {ids.len()} genes not in "
                "the atlas, dropped",
                stacklevel=2,
            )
        sets.append(atlas.gene_index(ids.filter(hit).to_list()))
    idx = _cells(cells)
    scores = atlas._inner.aucell(sets, idx, auc_type, max_rank).reshape(len(sets), -1)
    return pl.DataFrame(
        [pl.Series("cell", idx)]
        + [pl.Series(name, row) for name, row in zip(gene_sets, scores, strict=True)]
    )


@beartype
def hvg(
    atlas: Atlas,
    cells: Cells | None = None,
    *,
    loess_span: float = 0.3,
    clip_max: float | None = None,
) -> pl.DataFrame:
    """VST highly variable gene statistics, per experiment on its own genes.

    The statistics of each experiment are computed only from its selected
    cells, so the frame is the input for HVG selection per dataset, e.g. the
    union of each experiment's top genes for a blocked PCA. Reads every
    experiment's gene-major copy in full, whatever the selection.

    Args:
        atlas: The atlas.
        cells: Dense cell indices, distinct, `None` for every cell.
        loess_span: Span of the mean-variance loess fit.
        clip_max: Clip of the standardised values, `None` for the square root
            of the experiment's selected cell count.

    Returns:
        Long form, one row per experiment and measured gene: `experiment`,
        `gene_idx` (union), `gene_id`, `mean`, `var`, `var_exp`, `var_std` and
        `rank` (1 for the highest `var_std` within the experiment).

    Raises:
        ValueError: If a cell is out of range or repeated.
    """
    idx = np.arange(atlas.n_cells) if cells is None else _cells(cells)
    names = atlas.experiments["name"]
    frames = [
        pl.DataFrame(
            {
                "experiment": names[e],
                "gene_idx": atlas._gene_maps[e],
                "gene_id": atlas.genes["gene_id"].gather(atlas._gene_maps[e]),
                "mean": mean,
                "var": var,
                "var_exp": var_exp,
                "var_std": var_std,
            }
        )
        for e, mean, var, var_exp, var_std in atlas._inner.hvg(
            idx, loess_span, clip_max
        )
    ]
    return pl.concat(frames).with_columns(
        pl.col("var_std")
        .rank("ordinal", descending=True)
        .over("experiment")
        .cast(pl.UInt32)
        .alias("rank")
    )


@beartype
def pseudobulk(
    atlas: Atlas,
    cells: Cells,
    groups: np.ndarray | pl.Series | Sequence[str] | Sequence[int],
    *,
    kind: Literal["raw", "norm"] = "raw",
) -> tuple[pl.DataFrame, sp.csr_matrix]:
    """Pseudobulk cells by a label, within each experiment.

    A pseudobulk sample is the cells of one experiment that share a label:
    the key is always `(experiment, group)`, never a group pooled across
    experiments. Cells with a null label are left out.

    Args:
        atlas: The atlas.
        cells: Dense cell indices.
        groups: One label per cell, e.g. an obs column such as donor or sample
            fetched with `Atlas.obs(cells=cells)`.
        kind: `"raw"` sums the raw counts, `"norm"` averages the log-CPM.

    Returns:
        The samples (`experiment`, `group`, `n_cells`), and a CSR matrix of
        samples x union genes, `float64`. Row `i` is sample `i`. A gene the
        sample's experiment did not measure reads zero; see `Atlas.presence`.

    Raises:
        ValueError: If `groups` and `cells` differ in length, no cell has a
            label, or a cell is out of range.
    """
    idx = _cells(cells)
    labels = pl.Series("group", groups)
    if labels.len() != idx.size:
        raise ValueError(f"{labels.len()} labels for {idx.size} cells")
    if idx.size and (idx.min() < 0 or idx.max() >= atlas.n_cells):
        raise ValueError(f"cell indices must lie in [0, {atlas.n_cells})")
    exp = np.searchsorted(atlas._offsets, idx, side="right") - 1
    samples = (
        pl.DataFrame({"cell": idx, "experiment": atlas.experiments["name"].gather(exp)})
        .with_columns(labels)
        .drop_nulls("group")
        .group_by("experiment", "group", maintain_order=True)
        .agg(pl.col("cell"))
        .sort("experiment", "group")
    )
    if samples.height == 0:
        raise ValueError("no cell has a group label")
    members = [
        np.ascontiguousarray(c, dtype=np.int64) for c in samples["cell"].to_list()
    ]
    data, indices, indptr, shape = atlas._inner.pseudobulk(members, kind)
    return (
        samples.select(
            "experiment",
            "group",
            pl.col("cell").list.len().cast(pl.UInt32).alias("n_cells"),
        ),
        sp.csr_matrix((data, indices, indptr), shape=shape),
    )
