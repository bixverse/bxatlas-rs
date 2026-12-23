"""Atlas-scale, cloud-first storage for single cell counts."""

import io
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import scipy.sparse as sp
from beartype import beartype

from ._bxatlas import Atlas as _Atlas
from ._bxatlas import Experiment as _Experiment
from ._bxatlas import __version__
from ._bxatlas import auto_cell_order as _auto_cell_order
from ._bxatlas import h5ad_to_store as _h5ad_to_store
from ._bxatlas import ingest_store as _ingest_store
from ._bxatlas import read_h5ad_frame as _read_h5ad_frame
from ._bxatlas import set_read_settings as _set_read_settings

__all__ = [
    "Atlas",
    "Experiment",
    "__version__",
    "ingest_h5ad",
    "materialise",
    "set_read_settings",
]

###########
# Globals #
###########

# Must match OBS_FILE and VAR_FILE in src/manifest.rs.
OBS_FILE = "obs.parquet"
VAR_FILE = "ms/rna/var.parquet"
# Materialised store: var and presence sit next to the counts.
STORE_VAR_FILE = "var.parquet"
PRESENCE_FILE = "presence.parquet"
# Dense cell indices as every reader and method takes them.
Cells = np.ndarray | list[int] | range | pl.Series
# Strips the version off an Ensembl id; leaves symbols such as `AC1.1` alone.
ENSEMBL_VERSION = r"^(ENS[A-Z]*\d+)\.\d+$"

###########
# Helpers #
###########


@beartype
def _warn_isolated(urls: list[str], vars_: list[pl.DataFrame]) -> None:
    """Warn about experiments that share no gene id with any other.

    Usually a sign of mixed id types (symbols against Ensembl ids), which the
    union would keep apart without complaint.
    """
    if len(vars_) < 2:
        return
    # gene ids are unique within an experiment, so a count above 1 means shared
    shared = (
        pl.concat([v.select("gene_id") for v in vars_])
        .group_by("gene_id")
        .len()
        .filter(pl.col("len") > 1)["gene_id"]
        .implode()
    )
    isolated = [
        url
        for url, v in zip(urls, vars_, strict=True)
        if not v["gene_id"].is_in(shared).any()
    ]
    if isolated:
        warnings.warn(
            f"{isolated}: no gene ids in common with the other experiments; "
            "check that every experiment uses unversioned Ensembl ids",
            stacklevel=3,
        )


@beartype
def _column(name: str, col: tuple[str, Any]) -> pl.Series:
    """One decoded h5ad column as a polars Series; categoricals become strings."""
    kind, values = col
    match kind:
        case "int":
            return pl.Series(name, values, dtype=pl.Int32)
        case "float":
            return pl.Series(name, values, dtype=pl.Float64)
        case "bool":
            return pl.Series(name, values, dtype=pl.Boolean)
        case "str":
            return pl.Series(name, values, dtype=pl.String)
        case "cat":
            codes, categories = values
            valid = (codes >= 0) & (codes < len(categories))
            # gather turns a null index into a null value
            take = pl.select(
                pl.when(pl.lit(pl.Series(valid))).then(pl.lit(pl.Series(codes)))
            ).to_series()
            return pl.Series(name, categories, dtype=pl.String).gather(take)
        case _:
            raise ValueError(f"unknown column kind '{kind}'")


@beartype
def _h5ad_frame(h5ad: Path, group: str, index_name: str) -> pl.DataFrame:
    """Read the obs or var dataframe of an h5ad file, the index first."""
    idx, cols, _skipped = _read_h5ad_frame(h5ad, group)
    series = [_column(name, c) for name, c in cols]
    if idx is not None:
        series.insert(0, _column(index_name, idx))
    return pl.DataFrame(series)


@beartype
def _gene_table(
    var: pl.DataFrame, source: str
) -> tuple[pl.DataFrame, np.ndarray | None]:
    """Var with `gene_id` (unversioned) first, and the order that sorts it.

    The order is `None` when var is sorted already, which skips a reorder pass.

    Raises:
        ValueError: If `source` is not a string column, or its ids are missing
            or not unique once the version is stripped.
    """
    if source not in var.columns or var[source].dtype != pl.String:
        raise ValueError(f"var has no string column '{source}' for the gene ids")
    gene_id = var[source].str.replace(ENSEMBL_VERSION, "${1}").alias("gene_id")
    if gene_id.null_count() or gene_id.n_unique() != var.height:
        raise ValueError(f"gene ids in '{source}' are missing or not unique")
    var = var.select(gene_id, pl.exclude("gene_id"))
    gene_order = var["gene_id"].arg_sort().to_numpy().astype(np.int64)
    if np.all(gene_order == np.arange(gene_order.size)):
        return var, None
    return var, gene_order


@beartype
def _ingest(
    src: Path,
    out: Path,
    obs: pl.DataFrame,
    var: pl.DataFrame,
    gene_order: np.ndarray | None,
    cells_per_shard: int,
    cell_order: Literal["auto"] | Sequence[str] | np.ndarray | None,
    n_clusters: int | None,
    seed: int,
    keep: np.ndarray | None = None,
) -> dict[str, Any]:
    """Order the cells, write obs and var, then the counts from a local store.

    Args:
        src: Cell-based v5 store with the counts.
        out: Experiment directory.
        obs: One row per stored cell; with `keep`, per kept cell.
        var: From `_gene_table`, in store gene order.
        gene_order: From `_gene_table`.
        cells_per_shard: Cells per shard.
        cell_order: As in `ingest_h5ad`; an array indexes the rows of `obs`.
        n_clusters: k-means centroids for `"auto"`.
        seed: Seed for `"auto"`.
        keep: Sorted store cells to keep, row `i` of `obs` is store cell
            `keep[i]`. `None` keeps every cell.

    Returns:
        The manifest.
    """
    # the array case goes first: `== "auto"` on an array is elementwise
    match cell_order:
        case np.ndarray():
            cells = cell_order.astype(np.int64)
        case None:
            cells = None
        case "auto":
            cells = _auto_cell_order(src, n_clusters, seed).astype(np.int64)
            if keep is not None:
                # clusters come from every store cell; keep the order of the kept
                cells = np.searchsorted(keep, cells[np.isin(cells, keep)])
        case str():
            raise ValueError("pass sort columns as a list, e.g. ['cell_type']")
        case _:
            missing = [c for c in cell_order if c not in obs.columns]
            if missing:
                raise ValueError(f"obs has no columns {missing}")
            cells = (
                obs.with_row_index("_row")
                .sort(list(cell_order), nulls_last=True, maintain_order=True)["_row"]
                .to_numpy()
                .astype(np.int64)
            )
    if cells is not None and not np.array_equal(np.sort(cells), np.arange(obs.height)):
        raise ValueError("cell_order is not a permutation of the obs rows")
    store_cells = cells if keep is None else (keep if cells is None else keep[cells])
    # the manifest hashes both tables, so they go first
    (obs if cells is None else obs[cells]).write_parquet(out / OBS_FILE)
    (var if gene_order is None else var[gene_order]).write_parquet(out / VAR_FILE)
    return json.loads(_ingest_store(src, out, cells_per_shard, store_cells, gene_order))


##############
# Experiment #
##############


class Experiment:
    """An experiment opened for reading, locally or on object storage.

    Opening fetches the manifest only. Each read fetches the chunks of the
    requested cells (plus, on first touch, each shard's header and tail).
    """

    @beartype
    def __init__(self, url: str | Path) -> None:
        """Open an experiment.

        Args:
            url: `s3://bucket/prefix` (credentials and endpoint from the
                `AWS_*` environment variables) or a local directory.
        """
        self._inner = _Experiment(str(url))

    @property
    @beartype
    def n_cells(self) -> int:
        """Cells in the experiment."""
        return self._inner.n_cells

    @property
    @beartype
    def n_genes(self) -> int:
        """Genes in the `rna` measurement."""
        return self._inner.n_genes

    @property
    @beartype
    def manifest(self) -> dict[str, Any]:
        """The parsed manifest."""
        return json.loads(self._inner.manifest_json())

    @property
    @beartype
    def io_stats(self) -> dict[str, int]:
        """Requests made and bytes received since opening, manifest included.

        Bytes count what the store returned, including the gaps fetched when
        nearby chunk ranges are coalesced into one request.
        """
        requests, n_bytes = self._inner.io_stats()
        return {"requests": requests, "bytes": n_bytes}

    @beartype
    def read_cells(self, cells: Cells) -> sp.csr_matrix:
        """Read the raw counts of cells.

        Args:
            cells: Cell indices, in output row order. Repeats are allowed.

        Returns:
            CSR of shape `(len(cells), n_genes)`, `uint32` counts. Column `j` is
            row `j` of the experiment's `var.parquet`.
        """
        idx = np.ascontiguousarray(cells, dtype=np.int64)
        data, indices, indptr, shape = self._inner.read_cells(idx)
        return sp.csr_matrix((data, indices, indptr), shape=shape)


#########
# Atlas #
#########


class Atlas:
    """Several experiments read as one, over the union of their genes.

    Cells get a dense index valid for this atlas only: experiment `e` owns
    `first_cell[e]` to `first_cell[e] + n_cells[e]`. Genes are the union of
    the experiments' unversioned Ensembl ids, sorted.
    """

    @beartype
    def __init__(self, experiments: Sequence[str | Path]) -> None:
        """Open the manifests and gene tables of the experiments.

        Args:
            experiments: Experiment roots, in dense cell index order. Each needs
                a `var.parquet` (manifest version 3).

        Raises:
            ValueError: If an experiment has no obs or var table, or the
                experiments differ in their log-CPM target size.
            RuntimeError: If a table does not match its manifest entry.
        """
        self._urls = [str(u).rstrip("/") for u in experiments]
        self._exps = [_Experiment(u) for u in self._urls]
        manifests = [json.loads(e.manifest_json()) for e in self._exps]
        for url, m in zip(self._urls, manifests, strict=True):
            if m.get("obs") is None:
                raise ValueError(f"{url}: no obs table, re-ingest it")
        vars_ = [pl.read_parquet(e.read_table("var")) for e in self._exps]
        targets = {m["measurements"]["rna"]["target_size"] for m in manifests}
        if len(targets) > 1:
            raise ValueError(f"experiments differ in target size: {sorted(targets)}")
        _warn_isolated(self._urls, vars_)

        # metadata of a gene comes from the first experiment that measured it
        self._genes = (
            pl.concat(vars_, how="diagonal_relaxed")
            .unique("gene_id", keep="first", maintain_order=True)
            .sort("gene_id")
        )
        self._gene_maps = [
            self._genes["gene_id"]
            .search_sorted(v["gene_id"])
            .cast(pl.UInt32)
            .to_numpy()
            for v in vars_
        ]
        self._vars = vars_
        self._obs_bytes: dict[int, bytes] = {}
        self._obs_xxh3 = [m["obs"]["xxh3"] for m in manifests]
        n_cells = [m["n_cells"] for m in manifests]
        self._offsets = np.concatenate([[0], np.cumsum(n_cells, dtype=np.int64)])
        self._inner = _Atlas(
            self._urls,
            n_cells,
            self._gene_maps,
            self._genes.height,
            targets.pop() if targets else 0.0,
        )

    @property
    @beartype
    def n_cells(self) -> int:
        """Cells across all experiments."""
        return int(self._offsets[-1])

    @property
    @beartype
    def n_genes(self) -> int:
        """Genes in the union."""
        return self._genes.height

    @property
    @beartype
    def genes(self) -> pl.DataFrame:
        """The union genes: `gene_id` plus var columns, row `j` is gene `j`."""
        return self._genes

    @property
    @beartype
    def experiments(self) -> pl.DataFrame:
        """One row per experiment, in atlas order.

        Columns: `name` (last component of the url), `url`, `n_cells`,
        `n_genes`, `first_cell` (its first dense cell index) and `obs_xxh3`.
        """
        return pl.DataFrame(
            {
                "name": [u.rsplit("/", 1)[-1] for u in self._urls],
                "url": self._urls,
                "n_cells": np.diff(self._offsets),
                "n_genes": [v.height for v in self._vars],
                "first_cell": self._offsets[:-1],
                "obs_xxh3": self._obs_xxh3,
            }
        )

    @property
    @beartype
    def io_stats(self) -> pl.DataFrame:
        """Requests and bytes the atlas has read so far, per experiment.

        Counts the count reads (cells, genes, methods, materialise), each
        experiment from its first touch. Metadata fetched at open and by `obs`
        goes through separate readers and is not included.
        """
        stats = self._inner.io_stats()
        return pl.DataFrame(
            {
                "name": self.experiments["name"],
                "requests": [r for r, _ in stats],
                "bytes": [b for _, b in stats],
            }
        )

    @property
    @beartype
    def presence(self) -> pl.DataFrame:
        """Which experiment measured which union gene: `experiment`, `gene_idx`.

        Long form, one row per measured pair. A union gene an experiment does
        not list reads as zero in its cells but was never measured there.
        """
        return pl.DataFrame(
            {
                "experiment": np.repeat(
                    self.experiments["name"].to_numpy(),
                    [m.size for m in self._gene_maps],
                ),
                "gene_idx": np.concatenate(self._gene_maps),
            },
            schema={"experiment": pl.String, "gene_idx": pl.UInt32},
        )

    @beartype
    def _position(self, experiment: int | str) -> int:
        """Atlas position of an experiment given by position, name or url."""
        match experiment:
            case int():
                if not 0 <= experiment < len(self._urls):
                    raise ValueError(f"no experiment at position {experiment}")
                return experiment
            case str():
                hits = [
                    e
                    for e, u in enumerate(self._urls)
                    if experiment in (u, u.rsplit("/", 1)[-1])
                ]
                if len(hits) != 1:
                    raise ValueError(
                        f"'{experiment}' names {len(hits)} experiments, need one"
                    )
                return hits[0]

    @beartype
    def _obs_table(self, e: int, columns: Sequence[str] | None) -> pl.DataFrame:
        """Obs of experiment `e`, fetched and hash-checked once, then cached."""
        if e not in self._obs_bytes:
            self._obs_bytes[e] = self._exps[e].read_table("obs")
        cols = None if columns is None else list(columns)
        return pl.read_parquet(io.BytesIO(self._obs_bytes[e]), columns=cols)

    @beartype
    def obs(
        self,
        experiment: int | str | None = None,
        *,
        columns: Sequence[str] | None = None,
        cells: Cells | None = None,
    ) -> pl.DataFrame:
        """Cell metadata, led by the dense `cell` index and `experiment` name.

        Each experiment's `obs.parquet` is fetched once per atlas and cached.
        Experiments have their own columns; stacking several fills the columns
        one lacks with nulls.

        Args:
            experiment: Position, name or url of one experiment, or `None` for
                every experiment (or every one `cells` touches).
            columns: Obs columns to return, `None` for all.
            cells: Dense cell indices, in output row order, or `None` for every
                cell of the selected experiments.

        Returns:
            One row per cell.

        Raises:
            ValueError: If the experiment is unknown, a cell is out of range or
                outside the given experiment, or a column is missing.
        """
        names = self.experiments["name"]
        if cells is None:
            exps = (
                range(len(self._urls))
                if experiment is None
                else [self._position(experiment)]
            )
            frames = [
                self._obs_table(e, columns).select(
                    pl.int_range(pl.len(), dtype=pl.Int64)
                    .add(int(self._offsets[e]))
                    .alias("cell"),
                    pl.lit(names[e]).alias("experiment"),
                    pl.all(),
                )
                for e in exps
            ]
            return pl.concat(frames, how="diagonal_relaxed")

        idx = np.ascontiguousarray(cells, dtype=np.int64)
        if np.any((idx < 0) | (idx >= self.n_cells)):
            raise ValueError(f"cell indices must lie in [0, {self.n_cells})")
        exp = np.searchsorted(self._offsets, idx, side="right") - 1
        if experiment is not None and np.any(exp != self._position(experiment)):
            raise ValueError(f"cells outside experiment '{experiment}'")
        frames = []
        for e in np.unique(exp):
            pos = np.flatnonzero(exp == e)
            frames.append(
                self._obs_table(int(e), columns)[idx[pos] - self._offsets[e]].select(
                    pl.Series("cell", idx[pos]),
                    pl.lit(names[int(e)]).alias("experiment"),
                    pl.all(),
                    pl.Series("_pos", pos),
                )
            )
        if not frames:
            return pl.DataFrame(schema={"cell": pl.Int64, "experiment": pl.String})
        return pl.concat(frames, how="diagonal_relaxed").sort("_pos").drop("_pos")

    @beartype
    def var(self, experiment: int | str) -> pl.DataFrame:
        """Gene metadata of one experiment, row `j` is its local gene `j`.

        Leads with `gene_idx`, the union gene index of each local gene.
        """
        e = self._position(experiment)
        return self._vars[e].select(pl.Series("gene_idx", self._gene_maps[e]), pl.all())

    @beartype
    def gene_index(self, gene_ids: Sequence[str]) -> np.ndarray:
        """Union gene indices of gene ids; versions are stripped.

        Raises:
            ValueError: If a gene id is not in the union.
        """
        hits = (
            pl.DataFrame({"gene_id": list(gene_ids)}, schema={"gene_id": pl.String})
            .with_columns(pl.col("gene_id").str.replace(ENSEMBL_VERSION, "${1}"))
            .join(
                self._genes.select("gene_id").with_row_index("gene_idx"),
                on="gene_id",
                how="left",
                maintain_order="left",
            )
        )
        missing = hits.filter(pl.col("gene_idx").is_null())["gene_id"]
        if missing.len():
            raise ValueError(f"genes not in the atlas: {missing.head(5).to_list()}")
        return hits["gene_idx"].cast(pl.Int64).to_numpy()

    @beartype
    def read_cells(self, cells: Cells) -> sp.csr_matrix:
        """Read the raw counts of cells over the union genes.

        A gene an experiment did not measure has no entries for its cells.

        Args:
            cells: Dense cell indices, in output row order. Repeats are allowed.

        Returns:
            CSR of shape `(len(cells), n_genes)`, `uint32` counts.
        """
        idx = np.ascontiguousarray(cells, dtype=np.int64)
        data, indices, indptr, shape = self._inner.read_cells(idx)
        return sp.csr_matrix((data, indices, indptr), shape=shape)

    @beartype
    def read_genes(
        self,
        genes: Cells,
        *,
        cells: Cells | None = None,
    ) -> sp.csc_matrix:
        """Read the raw counts of genes from the experiments' gene-major copies.

        Args:
            genes: Union gene indices, in output column order.
            cells: Distinct dense cell indices in output row order, or `None`
                for all cells.

        Returns:
            CSC of shape `(cells, len(genes))`, `uint32` counts.
        """
        g = np.ascontiguousarray(genes, dtype=np.int64)
        c = None if cells is None else np.ascontiguousarray(cells, dtype=np.int64)
        data, indices, indptr, shape = self._inner.read_genes(g, c)
        return sp.csc_matrix((data, indices, indptr), shape=shape)


#############
# Functions #
#############


@beartype
def materialise(
    atlas: Atlas,
    cells: Cells,
    out_dir: str | Path,
    *,
    gene_file_mem_bytes: int | None = None,
) -> None:
    """Write cells of an atlas into a local bixverse store.

    The store holds the union of the genes measured by the experiments the
    cells come from. Next to the counts go `obs.parquet` (one row per store
    cell: `experiment`, `local_row`, then the experiment's obs columns),
    `var.parquet` (one row per store gene) and `presence.parquet` (`experiment`,
    `gene_idx`: the store genes each experiment measured, so "not measured"
    stays distinct from zero).

    Args:
        atlas: The atlas.
        cells: Dense cell indices; store cell `i` is `cells[i]`.
        out_dir: Store directory, created if missing.
        gene_file_mem_bytes: Phase buffer budget of the gene file build, `None`
            for the default of 2 GB.

    Raises:
        ValueError: If `cells` is empty or holds an index out of range.
    """
    out = Path(out_dir)
    idx = np.ascontiguousarray(cells, dtype=np.int64)
    if idx.size == 0:
        raise ValueError("no cells to materialise")
    store_genes = atlas._inner.materialise(idx, out, gene_file_mem_bytes)
    atlas.genes[store_genes].write_parquet(out / STORE_VAR_FILE)

    exp = np.searchsorted(atlas._offsets, idx, side="right") - 1
    local = idx - atlas._offsets[exp]
    obs = []
    presence = []
    for e in np.unique(exp):
        pos = np.flatnonzero(exp == e)
        url = atlas._urls[e]
        obs.append(
            atlas._obs_table(int(e), None)[local[pos]].with_columns(
                pl.lit(url).alias("experiment"),
                pl.Series("local_row", local[pos], dtype=pl.UInt32),
                pl.Series("_pos", pos),
            )
        )
        presence.append(
            pl.DataFrame(
                {
                    "experiment": url,
                    "gene_idx": np.searchsorted(store_genes, atlas._gene_maps[e]),
                },
                schema={"experiment": pl.String, "gene_idx": pl.UInt32},
            )
        )
    (
        pl.concat(obs, how="diagonal_relaxed")
        .sort("_pos")
        .drop("_pos")
        .select("experiment", "local_row", pl.exclude("experiment", "local_row"))
        .write_parquet(out / OBS_FILE)
    )
    pl.concat(presence).write_parquet(out / PRESENCE_FILE)


@beartype
def set_read_settings(
    preset: Literal["remote", "in_region"],
    *,
    max_requests: int | None = None,
    coalesce_gap: int | None = None,
) -> None:
    """Set how reads talk to object storage, for the whole process.

    One setting shared by every `Experiment` and `Atlas`. Takes precedence over
    the environment: `BXATLAS_READ_SETTINGS` (`remote` or `in_region`, default
    `remote`), with `BXATLAS_MAX_REQUESTS` and `BXATLAS_COALESCE_GAP`
    overriding single fields. The two values trade off: the best gap grows
    with bandwidth times latency over the requests in flight.

    Args:
        preset: `"remote"` outside the bucket's region (a laptop), or
            `"in_region"` on EC2 in the bucket's region.
        max_requests: Requests in flight, at least 1; the preset's if `None`.
        coalesce_gap: Chunk ranges at most this many bytes apart share one
            request; the preset's if `None`.
    """
    _set_read_settings(preset, max_requests, coalesce_gap)


@beartype
def ingest_h5ad(
    h5ad: str | Path,
    out_dir: str | Path,
    *,
    cells_per_shard: int,
    raw_slot: Literal["X", "raw", "layers.counts"] = "X",
    gene_id_column: str | None = None,
    cell_order: Literal["auto"] | Sequence[str] | np.ndarray | None = None,
    n_clusters: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Ingest an h5ad file into an experiment directory.

    Keeps every cell and gene. CSR and CSC `X` are supported, dense is not.
    Genes are stored sorted by unversioned Ensembl id (`gene_id`), so column
    `j` of a read is row `j` of `ms/rna/var.parquet`. Cells are stored in
    `cell_order`, and `obs.parquet` follows it. Categorical columns are stored
    as strings, and columns bixverse cannot decode are left out.

    Args:
        h5ad: The h5ad file.
        out_dir: Experiment directory, created if missing.
        cells_per_shard: Cells per shard; the last shard may hold fewer.
        raw_slot: Where the raw counts live.
        gene_id_column: var column holding the Ensembl ids, or `None` for the
            var index. The var index is kept as `var_index` either way.
        cell_order: `None` keeps the h5ad order. A list of obs columns sorts
            by them (stable, nulls last), e.g. cell type then sample. An
            integer array gives the h5ad row of every stored cell. `"auto"`
            clusters the cells by expression (HVG, PCA, k-means) and stores
            similar clusters next to each other.
        n_clusters: k-means centroids for `"auto"`, `None` for 32
            (at most the number of cells).
        seed: Seed for `"auto"`.

    Returns:
        The manifest.

    Raises:
        ValueError: If the gene ids are missing, not strings, or not unique
            once the version is stripped, if a sort column is not in obs, or if
            the cell order is not a permutation of the h5ad rows.
    """
    h5ad = Path(h5ad)
    out = Path(out_dir)
    obs = _h5ad_frame(h5ad, "obs", "cell_id")
    var = _h5ad_frame(h5ad, "var", "var_index")
    var, gene_order = _gene_table(
        var, "var_index" if gene_id_column is None else gene_id_column
    )
    out.joinpath(VAR_FILE).parent.mkdir(parents=True, exist_ok=True)
    tmp = out / ".ingest.bx"
    try:
        _h5ad_to_store(h5ad, tmp, raw_slot)
        return _ingest(
            tmp,
            out,
            obs,
            var,
            gene_order,
            cells_per_shard,
            cell_order,
            n_clusters,
            seed,
        )
    finally:
        tmp.unlink(missing_ok=True)
