from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
import pytest
from test_atlas import GENES_A, GENES_B, UNIVERSE, _universe, _write

import bxatlas
from bxatlas.catalogue import Catalogue


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Catalogue, np.ndarray, list[Path], Path]:
    xa = _write(tmp_path / "a.h5ad", GENES_A, 23, 1)
    xb = _write(tmp_path / "b.h5ad", GENES_B, 17, 2)
    exps = [tmp_path / "exp_a", tmp_path / "exp_b"]
    bxatlas.ingest_h5ad(tmp_path / "a.h5ad", exps[0], cells_per_shard=10)
    bxatlas.ingest_h5ad(tmp_path / "b.h5ad", exps[1], cells_per_shard=10)
    dense = np.vstack([_universe(xa, GENES_A), _universe(xb, GENES_B)])
    meta = tmp_path / "cat.ducklake"
    cat = Catalogue(meta, tmp_path / "cat_data")
    for e in exps:
        cat.register(e, obs_columns={"donor_id": "donor"})
    return cat, dense, exps, meta


def _snapshots(cat: Catalogue) -> int:
    return cat.con.sql("SELECT count(*) FROM bxcat.snapshots()").fetchall()[0][0]


def test_register_copies_genes_and_cells(setup: tuple) -> None:
    cat, _, exps, meta = setup
    assert cat.experiments()["url"].to_list() == [str(e) for e in exps]

    genes = cat.con.sql(
        "SELECT gene_id FROM bxcat.experiment_genes WHERE experiment_id = 1 "
        "ORDER BY gene_idx"
    ).pl()
    assert genes["gene_id"].to_list() == sorted(g.split(".")[0] for g in GENES_B)

    cells = cat.con.sql(
        "SELECT * FROM bxcat.cells WHERE experiment_id = 0 ORDER BY local_row"
    ).pl()
    obs = pl.read_parquet(exps[0] / "obs.parquet")
    assert cells["donor_id"].to_list() == obs["donor"].to_list()
    assert cells["cell_type_ontology_term_id"].null_count() == obs.height

    before = _snapshots(cat)
    cat.con.close()
    again = Catalogue(meta, meta.parent / "cat_data")
    assert again.experiments().height == 2
    assert _snapshots(again) == before


def test_select_reads_the_selected_cells(setup: tuple) -> None:
    cat, dense, exps, _ = setup
    atlas, cells = cat.select(
        "SELECT experiment_id, local_row FROM bxcat.cells WHERE donor_id = ?", ["d1"]
    )
    donors = pl.concat([pl.read_parquet(e / "obs.parquet") for e in exps])["donor"]
    want = np.flatnonzero((donors == "d1").to_numpy())
    np.testing.assert_array_equal(cells, want)
    assert atlas.genes["gene_id"].to_list() == UNIVERSE
    np.testing.assert_array_equal(atlas.read_cells(cells).toarray(), dense[want])


def test_select_opens_only_the_experiments_it_needs(setup: tuple) -> None:
    cat, dense, _, _ = setup
    atlas, cells = cat.select(
        "SELECT experiment_id, local_row FROM bxcat.cells WHERE experiment_id = 1"
    )
    assert atlas.n_cells == 17
    np.testing.assert_array_equal(cells, np.arange(17))
    cols = [UNIVERSE.index(g.split(".")[0]) for g in sorted(GENES_B)]
    np.testing.assert_array_equal(atlas.read_cells(cells).toarray(), dense[23:, cols])


def test_register_refuses_and_leaves_catalogue_unchanged(setup: tuple) -> None:
    cat, _, exps, _ = setup
    before = _snapshots(cat)
    with pytest.raises(ValueError, match="registered already"):
        cat.register(exps[0])
    with pytest.raises(ValueError, match="not harmonised"):
        cat.register(exps[0], obs_columns={"celltype": "donor"})
    with pytest.raises(ValueError, match="obs has no columns"):
        cat.register(exps[0], obs_columns={"donor_id": "nope"})
    assert _snapshots(cat) == before
    assert cat.experiments().height == 2


def test_remove_keeps_experiment_objects(setup: tuple) -> None:
    cat, _, exps, _ = setup
    before = _snapshots(cat)
    cat.remove(0)
    assert _snapshots(cat) == before + 1
    assert cat.experiments()["experiment_id"].to_list() == [1]
    n = cat.con.sql("SELECT count(*) FROM bxcat.cells").fetchall()[0][0]
    assert n == 17
    assert (exps[0] / "manifest.json").exists()
    assert cat.atlas().n_cells == 17
    assert cat.register(exps[0]) == 2
    assert _snapshots(cat) == before + 2

    # removing the newest experiment does not free its id
    cat.remove(2)
    assert cat.experiments()["experiment_id"].to_list() == [1]
    assert cat.register(exps[0]) == 3
    with pytest.raises(ValueError, match="not registered"):
        cat.atlas([2])
    with pytest.raises(ValueError, match="not registered"):
        cat.remove(2)


def test_reingested_experiment_is_refused(setup: tuple, tmp_path: Path) -> None:
    cat, _, exps, _ = setup
    bxatlas.ingest_h5ad(
        tmp_path / "a.h5ad",
        exps[0],
        cells_per_shard=10,
        cell_order=np.arange(23)[::-1].copy(),
    )
    with pytest.raises(ValueError, match="changed since registered"):
        cat.atlas()
    with pytest.raises(ValueError, match="changed since registered"):
        cat.select("SELECT experiment_id, local_row FROM bxcat.cells")
    assert cat.atlas([1]).n_cells == 17


def test_catalogue_path_with_quote(tmp_path: Path, setup: tuple) -> None:
    _, _, exps, _ = setup
    root = tmp_path / "it's here"
    root.mkdir()
    cat = Catalogue(root / "cat.ducklake", root / "cat_data")
    assert cat.register(exps[1]) == 0
    assert cat.atlas().n_cells == 17


class _RivalCommitsFirst:
    """A connection on which a rival writer commits before our first COMMIT."""

    def __init__(self, con: duckdb.DuckDBPyConnection, rival_sql: str) -> None:
        self._con = con
        self._rival_sql: str | None = rival_sql

    def execute(self, sql: str, *args: Any) -> Any:
        if sql == "COMMIT" and self._rival_sql:
            self._con.cursor().execute(f"BEGIN; {self._rival_sql}; COMMIT")
            self._rival_sql = None
        return self._con.execute(sql, *args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._con, name)


TAKE_ID = "UPDATE bxcat.state SET next_experiment_id = next_experiment_id + 1"


def test_concurrent_registration_gets_its_own_id(setup: tuple) -> None:
    cat, _, exps, _ = setup
    cat.remove(1)
    con = cat.con
    cat.con = _RivalCommitsFirst(
        con, f"{TAKE_ID}; INSERT INTO bxcat.experiments VALUES (2, 'rival', 1, 1, '')"
    )
    assert cat.register(exps[1]) == 3
    assert cat.experiments()["experiment_id"].to_list() == [0, 2, 3]
    n = con.sql("SELECT count(*) FROM bxcat.cells WHERE experiment_id = 3").fetchall()
    assert n == [(17,)]


def test_concurrent_registration_of_the_same_url_is_refused(setup: tuple) -> None:
    cat, _, exps, _ = setup
    cat.remove(1)
    cat.con = _RivalCommitsFirst(
        cat.con,
        f"{TAKE_ID}; INSERT INTO bxcat.experiments VALUES (2, '{exps[1]}', 17, 5, '')",
    )
    with pytest.raises(ValueError, match="registered already"):
        cat.register(exps[1])


def test_reopen_read_only_and_pinned(setup: tuple) -> None:
    cat, _, exps, meta = setup
    cat.remove(0)
    log = cat.snapshots()
    assert log["message"].to_list()[1:] == [
        "create catalogue",
        f"register {exps[0]}",
        f"register {exps[1]}",
        f"remove {exps[0]}",
    ]
    cat.con.close()

    ro = Catalogue(meta, read_only=True)
    assert ro.experiments()["experiment_id"].to_list() == [1]
    with pytest.raises(duckdb.InvalidInputException, match="read-only"):
        ro.register(exps[0])
    ro.con.close()

    before = Catalogue(meta, snapshot=int(log["snapshot_id"][-2]))
    assert before.experiments()["experiment_id"].to_list() == [0, 1]
    assert before.atlas().n_cells == 40
    with pytest.raises(duckdb.InvalidInputException, match="read-only"):
        before.remove(0)
    before.con.close()

    # the data path is remembered
    cat = Catalogue(meta)
    assert cat.register(exps[0]) == 2


def test_refuses_other_schema_versions(tmp_path: Path, setup: tuple) -> None:
    cat, _, _, meta = setup
    cat.con.execute("UPDATE bxcat.state SET schema_version = 2")
    cat.con.close()
    with pytest.raises(ValueError, match="schema version 2, this build reads 1"):
        Catalogue(meta)

    con = duckdb.connect()
    con.execute(f"INSTALL ducklake; LOAD ducklake; ATTACH 'ducklake:{tmp_path}/x' AS x")
    with pytest.raises(ValueError, match="no bxatlas tables"):
        con.close()
        Catalogue(tmp_path / "x", read_only=True)
