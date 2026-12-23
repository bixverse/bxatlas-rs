from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.stats import mannwhitneyu
from test_atlas import GENES_A, GENES_B, UNIVERSE, _universe, _write

import bxatlas
from bxatlas import methods


@pytest.fixture
def atlas(tmp_path: Path) -> tuple[bxatlas.Atlas, np.ndarray, list[Path]]:
    xa = _write(tmp_path / "a.h5ad", GENES_A, 60, 1)
    xb = _write(tmp_path / "b.h5ad", GENES_B, 40, 2)
    exps = [tmp_path / "exp_a", tmp_path / "exp_b"]
    bxatlas.ingest_h5ad(tmp_path / "a.h5ad", exps[0], cells_per_shard=25)
    bxatlas.ingest_h5ad(tmp_path / "b.h5ad", exps[1], cells_per_shard=25)
    dense = np.vstack([_universe(xa, GENES_A), _universe(xb, GENES_B)])
    return bxatlas.Atlas(exps), dense, exps


def test_obs_var_presence_and_gene_index(atlas) -> None:
    a, _, _ = atlas
    assert a.experiments["name"].to_list() == ["exp_a", "exp_b"]
    assert a.experiments["n_genes"].to_list() == [4, 3]

    obs = a.obs(columns=["donor"])
    assert obs.columns == ["cell", "experiment", "donor"]
    assert obs["cell"].to_list() == list(range(100))
    assert obs["experiment"].value_counts(sort=True)["count"].to_list() == [60, 40]

    sub = a.obs(cells=[70, 3, 61])
    assert sub["cell"].to_list() == [70, 3, 61]
    assert sub["experiment"].to_list() == ["exp_b", "exp_a", "exp_b"]
    assert sub["cell_id"].to_list() == ["b_10", "a_3", "b_1"]
    assert a.obs("exp_b")["cell"].to_list() == list(range(60, 100))
    with pytest.raises(ValueError, match="outside experiment"):
        a.obs("exp_a", cells=[70])

    assert a.var("exp_b")["gene_idx"].to_list() == [2, 3, 5]
    assert a.presence.filter(pl.col("experiment") == "exp_a")["gene_idx"].to_list() == [
        0,
        1,
        2,
        4,
    ]
    np.testing.assert_array_equal(a.gene_index(["ENSG06.9", "ENSG01"]), [5, 0])
    with pytest.raises(ValueError, match="not in the atlas"):
        a.gene_index(["ENSG99"])


def _reference_p(dense: np.ndarray, g1: np.ndarray, g2: np.ndarray, gene: int) -> float:
    """Two-sided asymptotic Mann-Whitney p on library-size normalised counts.

    Library sizes run over the genes the cell's experiment measured, which in
    the universe matrix is simply the row sum. A cell without counts stays
    all zero.
    """
    lib = dense.sum(1, keepdims=True)
    norm = np.divide(dense, lib, out=np.zeros_like(dense), where=lib > 0)
    return mannwhitneyu(
        norm[g1, gene], norm[g2, gene], use_continuity=False, method="asymptotic"
    ).pvalue


def test_mann_whitney_keeps_genes_both_experiments_measured(atlas) -> None:
    a, dense, _ = atlas
    g1, g2 = np.arange(0, 60), np.arange(60, 100)
    res = methods.mann_whitney(a, g1, g2, min_proportion=0.0)
    # only ENSG03 is measured by both experiments
    assert res["gene_id"].to_list() == ["ENSG03"]
    np.testing.assert_allclose(
        res["p_value"][0], _reference_p(dense, g1, g2, 2), rtol=1e-4
    )
    np.testing.assert_allclose(res["fdr"], res["p_value"])


def test_mann_whitney_within_one_experiment(atlas) -> None:
    a, dense, _ = atlas
    g1, g2 = np.arange(0, 30), np.arange(30, 60)
    res = methods.mann_whitney(a, g1, g2, min_proportion=0.0)
    assert res["gene_id"].to_list() == ["ENSG01", "ENSG02", "ENSG03", "ENSG05"]
    want = [_reference_p(dense, g1, g2, UNIVERSE.index(g)) for g in res["gene_id"]]
    np.testing.assert_allclose(res["p_value"], want, rtol=1e-4)
    with pytest.raises(ValueError, match="at least one cell"):
        methods.mann_whitney(a, g1, [])


def test_aucell_scores_each_experiment_on_its_own_genes(atlas, tmp_path) -> None:
    a, _, exps = atlas
    sets = {"shared": ["ENSG03", "ENSG01", "ENSG06"], "b_only": ["ENSG04.1"]}
    cells = np.array([65, 2, 99, 10])
    with pytest.warns(UserWarning, match="not in the atlas"):
        got = methods.aucell(a, {**sets, "x": ["ENSG03", "ENSG99"]}, cells)
    assert got.columns == ["cell", "shared", "b_only", "x"]
    assert got["cell"].to_list() == cells.tolist()
    # exp_a lacks ENSG04: NaN for its cells
    assert np.isnan(got["b_only"].to_numpy()[[1, 3]]).all()
    assert not np.isnan(got["b_only"].to_numpy()[[0, 2]]).any()

    # an atlas over one experiment gives the same scores for its cells
    with pytest.warns(UserWarning, match="'shared': 1 of 3"):
        only_b = methods.aucell(bxatlas.Atlas([exps[1]]), sets, [5, 39])
    np.testing.assert_allclose(
        got.filter(pl.col("cell").is_in([65, 99]))["shared"], only_b["shared"]
    )
    np.testing.assert_allclose(
        got.filter(pl.col("cell").is_in([65, 99]))["b_only"], only_b["b_only"]
    )


def test_hvg_per_experiment(atlas) -> None:
    a, _, _ = atlas
    res = methods.hvg(a)
    assert res.group_by("experiment", maintain_order=True).len()["len"].to_list() == [
        4,
        3,
    ]
    assert res.filter(pl.col("experiment") == "exp_b")["gene_id"].to_list() == [
        "ENSG03",
        "ENSG04",
        "ENSG06",
    ]
    top = res.filter(pl.col("rank") == 1)
    assert top.height == 2
    for row in top.iter_rows(named=True):
        within = res.filter(pl.col("experiment") == row["experiment"])
        assert row["var_std"] == within["var_std"].max()
    # a subset touching one experiment returns only that experiment
    assert methods.hvg(a, np.arange(60, 100))["experiment"].unique().to_list() == [
        "exp_b"
    ]


def test_pseudobulk_sums_within_experiment_and_group(atlas) -> None:
    a, dense, _ = atlas
    cells = np.arange(100)
    donors = a.obs(columns=["donor"])["donor"]
    samples, counts = methods.pseudobulk(a, cells, donors)
    assert samples.columns == ["experiment", "group", "n_cells"]
    assert samples.height == 4
    assert counts.shape == (4, len(UNIVERSE))
    exp = np.where(cells < 60, "exp_a", "exp_b")
    for i, row in enumerate(samples.iter_rows(named=True)):
        mask = (exp == row["experiment"]) & (donors.to_numpy() == row["group"])
        assert row["n_cells"] == mask.sum()
        np.testing.assert_array_equal(counts[i].toarray()[0], dense[mask].sum(0))
    with pytest.raises(ValueError, match="labels for"):
        methods.pseudobulk(a, cells, donors[:5])
