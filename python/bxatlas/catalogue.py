"""DuckLake catalogue over bxatlas experiments.

The catalogue is an index: which experiments exist, their genes and the
harmonised cell metadata, versioned by DuckLake snapshots. Experiments own
their bytes and stay readable without it. Everything in it is copied out of
the experiments, never registered in place: DuckLake's file maintenance
deletes registered parquet files it rewrites, which would delete experiment
objects.

Needs the `catalogue` extra (`duckdb`); the `ducklake` extension is
installed on first use.
"""

import json
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from beartype import beartype

from . import Atlas
from ._bxatlas import Experiment as _Experiment

###########
# Globals #
###########

CATALOGUE = "bxcat"
# Version of the tables below; a catalogue of any other version is refused.
SCHEMA_VERSION = 1
# Tries to commit a registration against concurrent ones before giving up.
REGISTER_ATTEMPTS = 5
# Harmonised cell columns, all strings, null when an experiment lacks them.
CELL_COLUMNS = (
    "cell_type_ontology_term_id",
    "tissue_ontology_term_id",
    "assay_ontology_term_id",
    "donor_id",
    "sample_id",
)
SCHEMA = f"""
CREATE TABLE {CATALOGUE}.state (schema_version INTEGER, next_experiment_id BIGINT);
INSERT INTO {CATALOGUE}.state VALUES ({SCHEMA_VERSION}, 0);
CREATE TABLE {CATALOGUE}.experiments (
    experiment_id BIGINT, url VARCHAR, n_cells BIGINT, n_genes BIGINT,
    obs_xxh3 VARCHAR
);
CREATE TABLE {CATALOGUE}.experiment_genes (
    experiment_id BIGINT, gene_idx INTEGER, gene_id VARCHAR
);
CREATE TABLE {CATALOGUE}.cells (
    experiment_id BIGINT, local_row BIGINT,
    {", ".join(f"{c} VARCHAR" for c in CELL_COLUMNS)}
);
ALTER TABLE {CATALOGUE}.experiment_genes SET PARTITIONED BY (experiment_id);
ALTER TABLE {CATALOGUE}.cells SET PARTITIONED BY (experiment_id);
"""

###########
# Helpers #
###########


@beartype
def _sql_string(s: str) -> str:
    """A quoted SQL string literal, for paths written into the ATTACH statement."""
    return "'" + s.replace("'", "''") + "'"


@beartype
def _harmonised(obs: pl.DataFrame, name: str, source: str) -> pl.Expr:
    """One harmonised column from obs as strings, null if obs lacks it."""
    if source in obs.columns:
        return pl.col(source).cast(pl.String).alias(name)
    return pl.lit(None, pl.String).alias(name)


#############
# Catalogue #
#############


class Catalogue:
    """A DuckLake catalogue of experiments.

    Tables, all keyed by `experiment_id`:

    - `experiments`: `url`, `n_cells`, `n_genes` and `obs_xxh3` (the
      manifest's hash of `obs.parquet`, which follows the cell order, so a
      reordering re-ingest changes it).
    - `experiment_genes`: `gene_idx` (local gene, the row of the experiment's
      `var.parquet`) and `gene_id` (unversioned Ensembl id).
    - `cells`: `local_row` plus the harmonised columns in `CELL_COLUMNS`.

    Query them through `con` as `bxcat.<table>`. Every `register` and `remove`
    is one DuckLake snapshot, listed by `snapshots`. A removed experiment is
    gone from the current tables and still there in the snapshots before it.
    """

    @beartype
    def __init__(
        self,
        metadata: str | Path,
        data_path: str | Path | None = None,
        *,
        read_only: bool = False,
        snapshot: int | None = None,
        con: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        """Attach a catalogue, creating it if missing.

        A `.ducklake` file takes one writing process, or any number of
        read-only ones. Writers on several machines need Postgres metadata.

        Args:
            metadata: DuckLake metadata database, e.g. a local `.ducklake` file
                or `postgres:dbname=...`.
            data_path: Where DuckLake writes its parquet files. Only needed to
                create a catalogue, which remembers it. `None` then puts them
                next to a local metadata file.
            read_only: Attach without write access. The catalogue must exist.
            snapshot: Attach as of this snapshot id, read-only.
            con: Connection to attach to, e.g. one with S3 secrets set up.
                `None` opens an in-memory one.

        Raises:
            ValueError: If the catalogue has another schema version, or is
                empty and attached read-only.
        """
        self.con = duckdb.connect() if con is None else con
        self.con.execute("INSTALL ducklake; LOAD ducklake")
        target = _sql_string(f"ducklake:{metadata}")
        options = []
        if data_path is not None:
            options.append(f"DATA_PATH {_sql_string(str(data_path))}")
        if snapshot is not None:
            options.append(f"SNAPSHOT_VERSION {snapshot}")
        elif read_only:
            options.append("READ_ONLY")
        attach = f"ATTACH {target} AS {CATALOGUE}"
        self.con.execute(f"{attach} ({', '.join(options)})" if options else attach)

        tables = self.con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE database_name = ?",
            [CATALOGUE],
        ).fetchall()
        if not tables:
            if read_only or snapshot is not None:
                raise ValueError(f"{metadata}: no bxatlas tables in this snapshot")
            with self._transaction("create catalogue"):
                self.con.execute(SCHEMA)
            return
        version = None
        if ("state",) in tables:
            version = self.con.execute(
                f"SELECT schema_version FROM {CATALOGUE}.state"
            ).fetchall()[0][0]
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"{metadata}: catalogue schema version {version}, this build "
                f"reads {SCHEMA_VERSION}; register the experiments in a new one"
            )

    @contextmanager
    @beartype
    def _transaction(self, message: str) -> Generator[None, None, None]:
        """Run a block as one snapshot with a commit message."""
        self.con.execute("BEGIN")
        try:
            yield
            self.con.execute(f"CALL {CATALOGUE}.set_commit_message(NULL, ?)", [message])
        except BaseException:
            self.con.execute("ROLLBACK")
            raise
        # a failed commit has already ended the transaction
        self.con.execute("COMMIT")

    @beartype
    def snapshots(self) -> pl.DataFrame:
        """The snapshots, oldest first: `snapshot_id`, `snapshot_time`, `message`.

        Pass a `snapshot_id` as `snapshot` when opening to go back to it.
        """
        return self.con.sql(
            "SELECT snapshot_id, snapshot_time, commit_message AS message "
            f"FROM {CATALOGUE}.snapshots() ORDER BY snapshot_id"
        ).pl()

    @beartype
    def experiments(self) -> pl.DataFrame:
        """The registered experiments, by `experiment_id`."""
        return self.con.sql(
            f"SELECT * FROM {CATALOGUE}.experiments ORDER BY experiment_id"
        ).pl()

    @beartype
    def register(
        self,
        url: str | Path,
        *,
        obs_columns: Mapping[str, str] | None = None,
    ) -> int:
        """Register an experiment, in one snapshot.

        Reads the manifest, `var.parquet` and `obs.parquet` (size and xxh3
        checked) and copies the gene ids and harmonised cell columns into the
        catalogue.

        Args:
            url: Experiment root, as readers will open it.
            obs_columns: Harmonised column to obs column, for names that differ.
                A harmonised column not mapped is taken from the obs column of
                the same name, or left null if there is none.

        Returns:
            The new `experiment_id`. Ids are never reused, not even after
            `remove`.

        Raises:
            ValueError: If the url is registered already, an `obs_columns` key
                is not a harmonised column, or a mapped obs column is missing.
            duckdb.TransactionException: If concurrent registrations kept
                getting in first.
        """
        url = str(url).rstrip("/")
        mapping = dict(obs_columns or {})
        unknown = set(mapping) - set(CELL_COLUMNS)
        if unknown:
            raise ValueError(f"not harmonised columns: {sorted(unknown)}")
        exp = _Experiment(url)
        obs = pl.read_parquet(exp.read_table("obs"))
        missing = set(mapping.values()) - set(obs.columns)
        if missing:
            raise ValueError(f"{url}: obs has no columns {sorted(missing)}")
        var = pl.read_parquet(exp.read_table("var"))
        obs_xxh3 = json.loads(exp.manifest_json())["obs"]["xxh3"]

        genes = pl.DataFrame(
            {
                "gene_idx": np.arange(var.height, dtype=np.int32),
                "gene_id": var["gene_id"],
            }
        )
        cells = obs.select(
            pl.int_range(obs.height, dtype=pl.Int64).alias("local_row"),
            *[_harmonised(obs, c, mapping.get(c, c)) for c in CELL_COLUMNS],
        )
        row = (url, exp.n_cells, exp.n_genes, obs_xxh3)
        for _ in range(REGISTER_ATTEMPTS - 1):
            try:
                return self._insert(row, genes, cells)
            except duckdb.TransactionException:
                continue
        return self._insert(row, genes, cells)

    @beartype
    def _insert(
        self,
        row: tuple[str, int, int, str],
        genes: pl.DataFrame,
        cells: pl.DataFrame,
    ) -> int:
        """Write one experiment in one snapshot and return its id.

        DuckLake has no unique keys, and two transactions that only insert both
        commit. Both updating the one row of `state` makes the second fail, so
        neither an id nor a url can be registered twice.
        """
        with self._transaction(f"register {row[0]}"):
            if self.con.execute(
                f"SELECT 1 FROM {CATALOGUE}.experiments WHERE url = ?", [row[0]]
            ).fetchone():
                raise ValueError(f"{row[0]}: registered already")
            eid = self.con.execute(
                f"SELECT next_experiment_id FROM {CATALOGUE}.state"
            ).fetchall()[0][0]
            self.con.execute(
                f"UPDATE {CATALOGUE}.state SET next_experiment_id = ?", [eid + 1]
            )
            self.con.execute(
                f"INSERT INTO {CATALOGUE}.experiments "
                "(experiment_id, url, n_cells, n_genes, obs_xxh3) "
                "VALUES (?, ?, ?, ?, ?)",
                [eid, *row],
            )
            for name, table in (("experiment_genes", genes), ("cells", cells)):
                keyed = table.select(
                    pl.lit(eid, pl.Int64).alias("experiment_id"), pl.all()
                )
                self.con.from_arrow(keyed.to_arrow()).insert_into(f"{CATALOGUE}.{name}")
        return eid

    @beartype
    def remove(self, experiment_id: int) -> None:
        """Drop an experiment from the catalogue, in one snapshot.

        Earlier snapshots still list it. Its objects stay where they are; the
        catalogue never deletes them.

        Raises:
            ValueError: If the id is not registered.
        """
        url = self._registered([experiment_id])["url"][0]
        with self._transaction(f"remove {url}"):
            for t in ("cells", "experiment_genes", "experiments"):
                self.con.execute(
                    f"DELETE FROM {CATALOGUE}.{t} WHERE experiment_id = ?",
                    [experiment_id],
                )

    @beartype
    def atlas(self, experiment_ids: Sequence[int] | None = None) -> Atlas:
        """Open registered experiments as one atlas, in `experiment_id` order.

        Args:
            experiment_ids: Experiments to open, `None` for all.

        Raises:
            ValueError: If an id is not registered, or an experiment changed
                since it was registered.
        """
        return self._open(self._registered(experiment_ids))

    @beartype
    def select(
        self, query: str, params: Sequence[Any] | None = None
    ) -> tuple[Atlas, np.ndarray]:
        """Select cells by SQL and open the atlas they live in.

        Args:
            query: SQL over `bxcat.*` returning `experiment_id` and `local_row`,
                e.g. `SELECT experiment_id, local_row FROM bxcat.cells WHERE
                cell_type_ontology_term_id = ?`.
            params: Query parameters.

        Returns:
            The atlas over the experiments the cells come from, and the cells as
            dense indices into it, sorted. Feed both to `materialise`.

        Raises:
            ValueError: If the query selects no cells, or an experiment changed
                since it was registered.
        """
        sel = (
            self.con.sql(query, params=params or [])
            .pl()
            .select("experiment_id", "local_row")
            .unique()
            .sort("experiment_id", "local_row")
        )
        if sel.height == 0:
            raise ValueError("query selected no cells")
        ids = sel["experiment_id"].unique(maintain_order=True).to_list()
        atlas = self._open(self._registered(ids))
        first = dict(zip(ids, atlas.experiments["first_cell"].to_list(), strict=True))
        cells = (
            sel["experiment_id"].replace_strict(first, return_dtype=pl.Int64)
            + sel["local_row"]
        ).to_numpy()
        return atlas, cells

    @beartype
    def _registered(self, experiment_ids: Sequence[int] | None) -> pl.DataFrame:
        """`experiment_id`, `url` and `obs_xxh3` of experiments, in id order."""
        reg = self.experiments().select("experiment_id", "url", "obs_xxh3")
        if experiment_ids is None:
            return reg
        missing = set(experiment_ids) - set(reg["experiment_id"])
        if missing:
            raise ValueError(f"experiments not registered: {sorted(missing)}")
        return reg.filter(pl.col("experiment_id").is_in(list(experiment_ids)))

    @beartype
    def _open(self, reg: pl.DataFrame) -> Atlas:
        """Open registered experiments, refusing any re-ingested since."""
        atlas = Atlas(reg["url"].to_list())
        changed = reg.filter(pl.col("obs_xxh3") != atlas.experiments["obs_xxh3"])
        if changed.height:
            raise ValueError(
                f"changed since registered, remove and register again: "
                f"{changed['url'].to_list()}"
            )
        return atlas
