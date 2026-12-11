"""Ingest of local bixverse `SingleCells` stores.

Needs the `bixverse` extra (`duckdb`).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import polars as pl
from beartype import beartype

from . import VAR_FILE, _gene_table, _ingest
from ._bxatlas import store_dims as _store_dims

###########
# Globals #
###########

# File names of a bixverse store directory.
CELLS_FILE = "counts_cells.bin"
ARCHIVE_FILE = "counts.bxa"
DB_FILE = "sc_duckdb.db"

#############
# Functions #
#############


@beartype
def ingest_bixverse(
    store_dir: str | Path,
    out_dir: str | Path,
    *,
    cells_per_shard: int,
    gene_id_column: str = "gene_id",
    cell_order: Literal["auto"] | Sequence[str] | np.ndarray | None = None,
    n_clusters: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Ingest a bixverse `SingleCells` store into an experiment directory.

    Reads the counts from `counts_cells.bin` and obs and var from the store's
    DuckDB (`sc_duckdb.db`). Keeps the cells with `to_keep` set and every gene.
    Genes are stored sorted by unversioned Ensembl id, cells in `cell_order`,
    as in `ingest_h5ad`. obs drops `cell_idx` and `to_keep`, var drops
    `gene_idx`.

    Args:
        store_dir: The bixverse store directory (`dir_data` in R).
        out_dir: Experiment directory, created if missing.
        cells_per_shard: Cells per shard; the last shard may hold fewer.
        gene_id_column: var column holding the Ensembl ids.
        cell_order: As in `ingest_h5ad`; an integer array indexes the kept
            cells. `"auto"` clusters on every stored cell, then keeps the order
            of the kept ones.
        n_clusters: k-means centroids for `"auto"`, `None` for 32
            (at most the number of cells).
        seed: Seed for `"auto"`.

    Returns:
        The manifest.

    Raises:
        ValueError: If the store has no `counts_cells.bin` (an archived store
            needs restoring in bixverse first), obs or var do not match the
            counts, no cell has `to_keep` set, or for the gene id and cell
            order errors of `ingest_h5ad`.
    """
    store = Path(store_dir)
    out = Path(out_dir)
    cells_bin = store / CELLS_FILE
    if not cells_bin.exists():
        if (store / ARCHIVE_FILE).exists():
            raise ValueError(f"{store}: only {ARCHIVE_FILE}, restore it in bixverse")
        raise ValueError(f"{store}: no {CELLS_FILE}")
    with duckdb.connect(str(store / DB_FILE), read_only=True) as con:
        obs = con.sql("SELECT * FROM obs ORDER BY cell_idx").pl()
        var = con.sql("SELECT * FROM var ORDER BY gene_idx").pl()

    n_cells, n_genes = _store_dims(cells_bin)
    # 1-based and dense in bixverse; anything else means the DB and the counts
    # went out of step, e.g. after filter_var_table
    if not np.array_equal(obs["cell_idx"].to_numpy(), np.arange(1, n_cells + 1)):
        raise ValueError(f"obs does not list the {n_cells} stored cells")
    if not np.array_equal(var["gene_idx"].to_numpy(), np.arange(1, n_genes + 1)):
        raise ValueError(f"var does not list the {n_genes} stored genes")
    # NULL counts as dropped, as in bixverse's get_cells_to_keep
    kept = obs["to_keep"].fill_null(False).to_numpy()
    if not kept.any():
        raise ValueError(f"{store}: no cell has to_keep set")
    keep = None if kept.all() else np.flatnonzero(kept).astype(np.int64)
    obs = obs.filter(pl.Series(kept)).drop("cell_idx", "to_keep")
    var, gene_order = _gene_table(var.drop("gene_idx"), gene_id_column)

    out.joinpath(VAR_FILE).parent.mkdir(parents=True, exist_ok=True)
    return _ingest(
        cells_bin,
        out,
        obs,
        var,
        gene_order,
        cells_per_shard,
        cell_order,
        n_clusters,
        seed,
        keep,
    )
