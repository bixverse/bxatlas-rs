from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest
from test_experiment import N_CELLS, N_GENES, _counts, _write

import bxatlas
from bxatlas._bxatlas import h5ad_to_store
from bxatlas.bixverse import ingest_bixverse


def _store(dir_: Path, keep: np.ndarray) -> np.ndarray:
    """A bixverse store laid out as `SingleCells` writes it; returns the counts."""
    x = _counts(3)
    _write(dir_ / "in.h5ad", x)
    dir_.joinpath("store").mkdir()
    h5ad_to_store(dir_ / "in.h5ad", dir_ / "store" / "counts_cells.bin", "X")
    obs = pl.DataFrame(
        {
            "cell_idx": np.arange(1, N_CELLS + 1),
            "cell_id": [f"c{i}" for i in range(N_CELLS)],
            "group": [f"g{i % 3}" for i in range(N_CELLS)],
            "to_keep": keep,
        }
    )
    # reversed and versioned, so ingest has to strip and sort them
    var = pl.DataFrame(
        {
            "gene_idx": np.arange(1, N_GENES + 1),
            "gene_id": [f"ENSG{N_GENES - j:011d}.2" for j in range(N_GENES)],
        }
    )
    with duckdb.connect(str(dir_ / "store" / "sc_duckdb.db")) as con:
        con.from_arrow(obs.to_arrow()).create("obs")
        con.from_arrow(var.to_arrow()).create("var")
    return x.toarray()


def test_ingest_bixverse_keeps_to_keep_cells_in_order(tmp_path: Path) -> None:
    keep = np.arange(N_CELLS) % 4 != 0
    x = _store(tmp_path, keep)
    m = ingest_bixverse(
        tmp_path / "store", tmp_path / "exp", cells_per_shard=10, cell_order=["group"]
    )
    assert m["n_cells"] == keep.sum()

    obs = pl.read_parquet(tmp_path / "exp" / "obs.parquet")
    assert obs.columns == ["cell_id", "group"]
    assert obs["group"].is_sorted()
    rows = [int(c[1:]) for c in obs["cell_id"]]
    assert sorted(rows) == np.flatnonzero(keep).tolist()
    var = pl.read_parquet(tmp_path / "exp" / "ms" / "rna" / "var.parquet")
    assert var["gene_id"].is_sorted() and not var["gene_id"].str.contains(r"\.").any()

    got = bxatlas.Experiment(tmp_path / "exp").read_cells(range(len(rows)))
    np.testing.assert_array_equal(got.toarray(), x[rows][:, ::-1])


def test_ingest_bixverse_refuses_bad_stores(tmp_path: Path) -> None:
    _store(tmp_path, np.zeros(N_CELLS, dtype=bool))
    with pytest.raises(ValueError, match="to_keep"):
        ingest_bixverse(tmp_path / "store", tmp_path / "a", cells_per_shard=10)
    with duckdb.connect(str(tmp_path / "store" / "sc_duckdb.db")) as con:
        con.sql("UPDATE obs SET to_keep = TRUE")
        con.sql("DELETE FROM var WHERE gene_idx = 1")
    with pytest.raises(ValueError, match="stored genes"):
        ingest_bixverse(tmp_path / "store", tmp_path / "b", cells_per_shard=10)
    assert not list((tmp_path / "b").rglob("*.parquet"))
    (tmp_path / "store" / "counts_cells.bin").rename(tmp_path / "store" / "counts.bxa")
    with pytest.raises(ValueError, match="restore"):
        ingest_bixverse(tmp_path / "store", tmp_path / "c", cells_per_shard=10)


def test_ingest_bixverse_refuses_old_format(tmp_path: Path) -> None:
    _store(tmp_path, np.ones(N_CELLS, dtype=bool))
    with (tmp_path / "store" / "counts_cells.bin").open("r+b") as f:
        f.seek(8)  # little-endian u32 format version
        f.write((2).to_bytes(4, "little"))
    with pytest.raises(ValueError, match="format v2"):
        ingest_bixverse(tmp_path / "store", tmp_path / "exp", cells_per_shard=10)
    assert not list((tmp_path / "exp").rglob("*.parquet"))
