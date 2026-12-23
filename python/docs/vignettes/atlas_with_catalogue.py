# %% [markdown]
# # An atlas with a DuckLake catalogue
#
# `bxatlas.Atlas` wants a list of experiment paths. Fine for two, painful for
# two hundred, and it can't tell you where the B cells from blood are. That's
# the catalogue's job: a [DuckLake](https://ducklake.select) database that
# knows which experiments exist, which genes they measured and what every cell
# is. You select cells with SQL and get an atlas back.
#
# Two layers, and it pays to keep them apart in your head:
#
# - **Experiments** own the counts. Each is a directory with a manifest, and
#   it's readable without any catalogue.
# - **The catalogue** is an index over them. It holds copies of the gene ids
#   and a handful of harmonised cell columns, never the counts. Lose it and
#   you register the experiments again.
#
# DuckLake splits the catalogue itself in two as well: the metadata (tables,
# snapshots) lives in a database, a local file or Postgres, and the rows live
# in parquet files under a data path, locally or on S3.
#
# This runs locally on the two PBMC batches from
# [the other vignette](https://bixverse.github.io/bxatlas-rs/vignettes/pbmc_two_batches/).
# The last section has the S3 and Postgres version. You need the `catalogue`
# extra, and anndata to touch up the h5ad files.

# %%
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import anndata as ad
import polars as pl

import bxatlas
from bxatlas.catalogue import CELL_COLUMNS, Catalogue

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
root = Path(tempfile.mkdtemp(prefix="bxatlas_catalogue_"))

# %% [markdown]
# ## Harmonise, then ingest
#
# The catalogue carries these columns for every cell, whatever the experiment
# calls them:

# %%
CELL_COLUMNS

# %% [markdown]
# Renames are cheap, you can map them when you register. Values are on you.
# If one dataset says "blood" and the next "PBMC", SQL won't find both, so
# put ontology ids into obs before ingest. Everything else in obs stays in the
# experiment's own `obs.parquet`.

# %%
ASSAY = {"pbmc3k": "EFO:0009901", "pbmc4k": "EFO:0009899"}  # 10x 3' v1 and v2

for name, assay in ASSAY.items():
    adata = ad.read_h5ad(data / f"{name}.h5ad")
    adata.obs["tissue_ontology_term_id"] = "UBERON:0000178"  # blood
    adata.obs["assay_ontology_term_id"] = assay
    adata.write_h5ad(root / f"{name}.h5ad")
    bxatlas.ingest_h5ad(
        root / f"{name}.h5ad", root / "experiments" / name, cells_per_shard=1000
    )

# %% [markdown]
# ## Create the catalogue
#
# The first call creates it. `data_path` is where DuckLake puts its parquet
# files. It's remembered, so you only pass it once. Keep it away from the
# experiments: DuckLake owns that directory and deletes files in it when you
# run its maintenance.

# %%
cat = Catalogue(root / "atlas.ducklake", root / "catalogue_data")

# %% [markdown]
# ## Register
#
# `register` reads the manifest, obs and var, checks their hashes and copies
# what it needs. `obs_columns` maps harmonised names to yours. A harmonised
# column you don't map is taken from the obs column of the same name, and is
# null if there is none. Here that's the cell type, since nobody has annotated
# these cells yet.
#
# The url goes into the catalogue as you write it, and that's what everyone
# opens later. Use absolute paths or `s3://` urls. (Only the output below is
# shortened, this one lives in a temp directory.)

# %%
for name in ASSAY:
    cat.register(
        root / "experiments" / name,
        obs_columns={"donor_id": "Individual", "sample_id": "Sample"},
    )
shorten = pl.col("url").str.replace(f"{root}/", "", literal=True)
cat.experiments().with_columns(shorten)

# %% [markdown]
# ## Ask questions
#
# Three tables, `bxcat.experiments`, `bxcat.experiment_genes` and
# `bxcat.cells`, all keyed by `experiment_id`. `cat.con` is a plain DuckDB
# connection. None of this touches a count.

# %%
cat.con.sql("""
        SELECT url.split('/')[-1] AS experiment, assay_ontology_term_id, count(*) AS n
        FROM bxcat.cells JOIN bxcat.experiments USING (experiment_id)
        GROUP BY ALL ORDER BY ALL
    """).pl()

# %% [markdown]
# Which experiments measured CD3E and MS4A1? Ids are unversioned Ensembl.

# %%
cat.con.sql("""
        SELECT gene_id, list(experiment_id ORDER BY experiment_id) AS experiments
        FROM bxcat.experiment_genes
        WHERE gene_id IN ('ENSG00000198851', 'ENSG00000156738')
        GROUP BY gene_id ORDER BY gene_id
    """).pl()

# %% [markdown]
# ## Select cells, get an atlas
#
# `select` takes any SQL that returns `experiment_id` and `local_row`. It opens
# only the experiments those cells live in and hands back the atlas plus the
# cells as indices into it. From there it's the same `Atlas` as in the other
# vignette: read, run `bxatlas.methods`, or materialise.

# %%
atlas, cells = cat.select(
    "SELECT experiment_id, local_row FROM bxcat.cells "
    "WHERE tissue_ontology_term_id = ? AND assay_ontology_term_id = ?",
    ["UBERON:0000178", "EFO:0009899"],
)
bxatlas.materialise(atlas, cells, root / "blood_v2")
atlas.experiments.select("name", "n_cells")

# %% [markdown]
# No SQL needed if you want whole experiments: `cat.atlas()` opens all of them,
# `cat.atlas([0])` some.
#
# ## Re-ingest
#
# `local_row` follows the cell order of the experiment. Re-ingest with another
# order and the catalogue points at the wrong cells. It notices, because it
# keeps the hash of `obs.parquet`, and refuses:

# %%
bxatlas.ingest_h5ad(
    root / "pbmc3k.h5ad",
    root / "experiments" / "pbmc3k",
    cells_per_shard=1000,
    cell_order="auto",
    n_clusters=16,
)
try:
    cat.atlas()
except ValueError as e:
    print(str(e).replace(f"{root}/", ""))

# %% [markdown]
# Remove it and register it again. It gets a new id, old ones are never
# reused. `remove` only touches the catalogue, your files stay.

# %%
cat.remove(0)
cat.register(
    root / "experiments" / "pbmc3k",
    obs_columns={"donor_id": "Individual", "sample_id": "Sample"},
)
cat.experiments().select("experiment_id", "n_cells")

# %% [markdown]
# On a shared atlas, don't overwrite. Ingest into a new directory
# (`pbmc3k_v2`), register that and remove the old entry. Anyone pinned to an
# older snapshot can then still read what they had.
#
# ## Snapshots
#
# Every `register` and `remove` is one snapshot. Write the id down next to
# your results and you can go back to that exact selection.

# %%
log = cat.snapshots()
cat.con.close()
log.select("snapshot_id", pl.col("message").str.replace(f"{root}/", "", literal=True))

# %% [markdown]
# Three back is before the re-ingest, with the old id 0:

# %%
pinned = Catalogue(root / "atlas.ducklake", snapshot=int(log["snapshot_id"][-3]))
pinned.experiments().select("experiment_id", "n_cells")

# %% [markdown]
# A pinned catalogue is read-only. For the latest state without write access,
# use `read_only=True`. A `.ducklake` file takes one writing process or many
# read-only ones, not both, so close the connection when you're done writing.

# %%
pinned.con.close()
reader = Catalogue(root / "atlas.ducklake", read_only=True)
reader.con.sql("SELECT count(*) AS n_cells FROM bxcat.cells").pl()

# %% [markdown]
# ## On S3, for a team
#
# Same code, three changes: the experiments sit in a bucket, so does the data
# path, and the metadata moves to Postgres so several people can write at
# once. Registrations that collide are retried, and nobody gets the same id.
#
# 1. Ingest locally and upload. The manifest goes last: an experiment without
#    one doesn't exist yet, so nobody opens half an upload.
#
#    ```bash
#    aws s3 cp --recursive --exclude manifest.json pbmc3k s3://bucket/atlas/pbmc3k
#    aws s3 cp pbmc3k/manifest.json s3://bucket/atlas/pbmc3k/manifest.json
#    ```
#
# 2. Give both sides credentials. bxatlas reads the `AWS_*` environment
#    variables, DuckDB wants a secret. With an SSO profile, export the
#    variables first:
#
#    ```bash
#    eval "$(aws configure export-credentials --format env)"
#    export AWS_REGION=eu-west-2
#    ```
#
# 3. Hand the connection to the catalogue. The metadata string is a normal
#    Postgres one. Leave the password out of it and set `PGPASSWORD`.
#
#    ```python
#    con = duckdb.connect()
#    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL aws; LOAD aws")
#    con.execute("CREATE SECRET (TYPE s3, PROVIDER credential_chain)")
#    cat = Catalogue(
#        "postgres:host=db.internal dbname=atlas user=me",
#        "s3://bucket/atlas_catalogue/",
#        con=con,
#    )
#    cat.register("s3://bucket/atlas/pbmc3k")
#    ```
#
# The Postgres database has to exist, DuckLake makes its own tables in it. On
# EC2 in the bucket's region, call `bxatlas.set_read_settings("in_region")`.
