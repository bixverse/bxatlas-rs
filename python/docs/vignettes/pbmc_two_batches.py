# %% [markdown]
# # Two PBMC batches as a small atlas
#
# This walks through the whole loop on a toy atlas: ingest two h5ad files,
# open them as one atlas, look at the metadata, run a few analyses straight
# against the stored counts, and materialise a subset into a local bixverse
# store for everything that needs repeated passes.
#
# The data are the 10x PBMC 3k (Chromium v1) and PBMC 4k (Chromium v2) sets
# from [bixverse-data](https://github.com/GregorLueg/bixverse-data). Two
# donors, two chemistries, two Cell Ranger versions and, which matters here,
# two slightly different gene panels. Nothing in here needs a bucket: an
# experiment is a directory, locally or on S3, and the code is the same.

# %%
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl

import bxatlas
from bxatlas import methods

DATA_URL = (
    "https://github.com/GregorLueg/bixverse-data/releases/download/"
    "v1.0.0/pbmc_batches.tar.gz"
)
cache = Path("~/.cache/bixverse").expanduser()
if not (cache / "pbmc_batches").exists():
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "pbmc_batches.tar.gz"
    urllib.request.urlretrieve(DATA_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(cache, filter="data")
data = cache / "pbmc_batches"
work = Path(tempfile.mkdtemp(prefix="bxatlas_pbmc_"))

# %% [markdown]
# ## Ingest
#
# `ingest_h5ad` writes one experiment directory per file: a manifest, obs and
# var as parquet, the counts as sharded cell-major files and a gene-major
# copy. Three decisions are made at ingest and cannot be changed without
# re-ingesting:
#
# - **Gene ids.** Genes are keyed by unversioned Ensembl id, which is how
#   experiments line up in an atlas. Both files carry the ids in the var
#   index, so the default `gene_id_column=None` does. If your ids live in a
#   column, name it. Symbols will ingest, but two experiments only share the
#   genes whose strings match, and `Atlas` warns if an experiment shares none.
# - **Where the raw counts live.** `raw_slot` is `"X"`, `"raw"` or
#   `"layers.counts"`. bxatlas stores integer counts and derives log-CPM on
#   read.
# - **Cell order.** Cells are stored in the order you pick and obs follows
#   it. Order changes speed, never results: a selection is read as ranges of
#   neighbouring cells, so cells you tend to select together should sit
#   together. `None` keeps the file order. A list of obs columns sorts by them
#   (cell type then sample is the usual choice when labels exist). `"auto"`
#   clusters cells by expression (HVG, PCA, k-means) and stores similar
#   clusters next to each other, for data without labels. An integer array is
#   your own permutation.
#
# `cells_per_shard` sets the shard size, the unit a reader opens. At atlas
# scale 10k to 50k cells is sensible; here it is small so each experiment
# has a few shards.
#
# The 3k set keeps its file order, the 4k set gets an expression-driven one.

# %%
pbmc3k = bxatlas.ingest_h5ad(
    data / "pbmc3k.h5ad", work / "pbmc3k", cells_per_shard=1000
)
pbmc4k = bxatlas.ingest_h5ad(
    data / "pbmc4k.h5ad",
    work / "pbmc4k",
    cells_per_shard=1000,
    cell_order="auto",
    n_clusters=16,
)
print(pbmc3k["n_cells"], pbmc4k["n_cells"])

# %% [markdown]
# ## Open the atlas
#
# An `Atlas` is a list of experiment roots, local paths or `s3://` urls
# (credentials from the usual `AWS_*` variables). Opening reads each manifest
# and var table and builds the union of the genes. Cells get a dense index
# valid for this atlas: experiment `e` owns `first_cell[e]` to
# `first_cell[e] + n_cells[e] - 1`. With more than a
# handful of experiments you want a catalogue, see `atlas_with_catalogue.py`.
# It hands you the same object.

# %%
atlas = bxatlas.Atlas([work / "pbmc3k", work / "pbmc4k"])
print(atlas.experiments)
print(atlas.n_cells, atlas.n_genes)

# %% [markdown]
# The two panels differ. `presence` says which experiment measured which
# union gene, so "not measured" never passes for zero.

# %%
measured = atlas.presence.group_by("gene_idx").len()
print(
    f"{atlas.n_genes} union genes, {measured.filter(pl.col('len') == 2).height} "
    "measured by both"
)

# %% [markdown]
# ## Metadata
#
# `obs` returns cell metadata led by the dense `cell` index and the
# experiment name. One experiment, several, or just the cells you pass, in
# that order. Each experiment's obs table is fetched once and cached on the
# atlas. `var` is one experiment's gene table, `genes` the union.

# %%
print(atlas.obs(columns=["Individual", "Chemistry"]).head())
print(atlas.obs("pbmc4k", cells=[2700, 2701]).select("cell", "Barcode"))
print(atlas.var("pbmc3k").head(3))

# %% [markdown]
# Gene sets come as symbols more often than not. The union table carries the
# var columns, so mapping is a join.

# %%
MARKERS = {
    "T": ["CD3D", "CD3E", "IL7R", "TRAC"],
    "B": ["MS4A1", "CD79A", "CD79B", "BANK1"],
    "NK": ["NKG7", "GNLY", "KLRD1", "PRF1"],
    "Mono": ["LYZ", "CD14", "S100A8", "FCN1"],
}


def to_ids(symbols: list[str]) -> list[str]:
    return atlas.genes.filter(pl.col("Symbol").is_in(symbols))["gene_id"].to_list()


gene_sets = {name: to_ids(syms) for name, syms in MARKERS.items()}

# %% [markdown]
# ## Analyses on the atlas
#
# These read the counts once, straight from the experiments. They are the
# bixverse implementations; bxatlas decides which reader and which genes.
#
# ### AUCell
#
# Every cell is ranked among the genes its own experiment measured, and each
# set is cut down to what that experiment measured. Here a cell gets the
# label of its best scoring set: a crude annotation, but enough to work with.

# %%
all_cells = np.arange(atlas.n_cells)
scores = methods.aucell(atlas, gene_sets, all_cells)
labels = scores.select(
    "cell",
    pl.concat_list(list(MARKERS))
    .list.arg_max()
    .replace_strict(dict(enumerate(MARKERS)), return_dtype=pl.String)
    .alias("label"),
)
obs = atlas.obs(columns=["Individual"]).join(labels, on="cell")
print(obs.group_by("experiment", "label").len().sort("experiment", "label"))

# %% [markdown]
# ### Differential expression
#
# Mann-Whitney between two groups on log-CPM. Groups may span experiments; a
# gene is then tested only if every experiment behind either group measured
# it, and the FDR runs over the genes tested. B cells against everything
# else:

# %%
b_cells = obs.filter(pl.col("label") == "B")["cell"]
rest = obs.filter(pl.col("label") != "B")["cell"]
dge = methods.mann_whitney(atlas, b_cells, rest, min_proportion=0.1)
top = (
    dge.join(atlas.genes.select("gene_id", "Symbol"), on="gene_id")
    .filter(pl.col("fdr") < 0.05)
    .sort("auroc", descending=True)
    .head(10)
)
print(top.select("Symbol", "lfc", "auroc", "prop1", "prop2", "fdr"))

# %% [markdown]
# ### Pseudobulk
#
# Sum the raw counts of cells sharing a label. A sample never pools cells
# across experiments, so the rows are (experiment, label) pairs, ready for
# edgeR or DESeq2-style tools.

# %%
samples, bulk = methods.pseudobulk(atlas, obs["cell"], obs["label"])
print(samples)
print(bulk.shape, bulk.dtype)

# %% [markdown]
# ### Highly variable genes per experiment
#
# VST statistics per experiment, on its own genes. Selecting HVGs per
# dataset and taking the union is the usual input for a PCA that blocks on
# the dataset.

# %%
hvg = methods.hvg(atlas)
per_exp = hvg.filter(pl.col("rank") <= 2000)
union_hvg = per_exp["gene_idx"].unique().sort()
print(per_exp.group_by("experiment").len(), len(union_hvg))

# %% [markdown]
# ## Materialise for repeat analysis
#
# Anything iterative (PCA, kNN, clustering, integration) runs on a local
# bixverse store. `materialise` writes the selected cells over the union of
# the genes their experiments measured, plus `obs.parquet`,
# `var.parquet` and `presence.parquet`. Open it with bixverse (R or Python)
# and carry on there.

# %%
out = work / "b_cells"
bxatlas.materialise(atlas, b_cells, out)
print(sorted(p.name for p in out.iterdir()))
print(pl.read_parquet(out / "obs.parquet").select("experiment", "local_row").head(3))
