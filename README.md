[![CI](https://github.com/bixverse/bxatlas-rs/actions/workflows/test.yml/badge.svg)](https://github.com/bixverse/bxatlas-rs/actions/workflows/test.yml)
[![Crates.io](https://img.shields.io/crates/v/bxatlas-rs.svg)](https://crates.io/crates/bxatlas-rs)
[![PyPI](https://img.shields.io/pypi/v/bxatlas.svg)](https://pypi.org/project/bxatlas/)
[![docs.rs](https://img.shields.io/docsrs/bxatlas-rs)](https://docs.rs/bxatlas-rs)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# bxatlas-rs

---

<p align="center">
  <a href="https://github.com/bixverse">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-dark.png">
      <img alt="Part of bixverse" src="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-light.png" width="240">
    </picture>
  </a>
</p>

> **Pre-release.** The API and the on-disk layout can still change between
> versions. Expect to re-ingest, and keep your source files.

Atlas-scale, cloud-first storage for single cell counts. Think TileDB-SOMA,
built on the bixverse v5 chunk codec: tens of millions of cells across many
datasets on S3, selected remotely, analysed in place when one pass is enough
and materialised locally when it isn't.

## What you get

- **Ingest** an h5ad file or a local bixverse store into an *experiment*: a
  directory (local or on S3) with a manifest, `obs.parquet`, `var.parquet`,
  sharded cell-major counts and a gene-major copy. Every object is hashed in
  the manifest; a mismatch is an error, never zeros.
- **Open many experiments as one `Atlas`** over the union of their genes,
  keyed by unversioned Ensembl id. Which experiment measured which gene stays
  explicit, so "not measured" never passes for zero.
- **Browse metadata**: experiments, obs (by experiment, columns, cells), var,
  the union gene table.
- **Analyse on the atlas**, straight from the stored counts: Mann-Whitney
  DGE, AUCell, per-experiment HVG statistics, pseudobulk. The numerics are
  bixverse's.
- **Materialise** a selection into a plain local bixverse store and carry on
  in bixverse (R or Python) for anything iterative: PCA, kNN, clustering,
  integration.
- **Catalogue** experiments in DuckLake: select cells by SQL over harmonised
  columns, pin snapshots, share it through Postgres (`bxatlas.catalogue`,
  optional).

## Install

```bash
uv pip install bxatlas                # Python
uv pip install "bxatlas[catalogue]"   # plus the DuckLake catalogue
cargo add bxatlas-rs                  # Rust, the library is called `bxatlas`
```

From source you need Rust, uv and cmake 3.26 or newer (libhdf5 is built from
source and linked statically).

```bash
cd python
uv python pin 3.13   # h5py has no wheel for newer Pythons yet
uv sync
uv run maturin develop --release
```

Extras: `catalogue` (DuckLake catalogue) and `bixverse` (ingest from a local
bixverse `SingleCells` store) pull in duckdb.

## Quick start

```python
import numpy as np
import polars as pl

import bxatlas
from bxatlas import methods

# one experiment per h5ad
bxatlas.ingest_h5ad("pbmc3k.h5ad", "atlas/pbmc3k", cells_per_shard=10_000)
bxatlas.ingest_h5ad(
    "pbmc4k.h5ad", "atlas/pbmc4k", cells_per_shard=10_000, cell_order="auto"
)

# local paths or s3:// urls, same code
atlas = bxatlas.Atlas(["atlas/pbmc3k", "atlas/pbmc4k"])
atlas.experiments                       # name, url, n_cells, n_genes, first_cell
obs = atlas.obs(columns=["Individual"]) # led by the dense `cell` index
atlas.var("pbmc3k")                     # one experiment's genes
atlas.genes                             # the union

# one-pass analyses against the stored counts
scores = methods.aucell(atlas, {"T": ["ENSG00000167286", "ENSG00000198851"]}, obs["cell"])
t_cells = scores.filter(pl.col("T") > 0.2)["cell"]
rest = np.setdiff1d(obs["cell"].to_numpy(), t_cells.to_numpy())
dge = methods.mann_whitney(atlas, t_cells, rest)
samples, counts = methods.pseudobulk(atlas, obs["cell"], obs["Individual"])
hvg = methods.hvg(atlas)                # long form, per experiment

# everything iterative runs on a local store
bxatlas.materialise(atlas, t_cells, "t_cells/")
```

The
[PBMC vignette](https://bixverse.github.io/bxatlas-rs/vignettes/pbmc_two_batches/)
runs the full loop on the two PBMC batches from bixverse-data. All Python docs
are at <https://bixverse.github.io/bxatlas-rs/>.

## Set up a catalogue

More than a handful of experiments? Register them once and select by SQL:

```python
from bxatlas.catalogue import Catalogue

# a local file for the metadata, a directory for DuckLake's parquet files
cat = Catalogue("atlas.ducklake", "catalogue_data")
cat.register("/data/atlas/pbmc3k", obs_columns={"donor_id": "Individual"})

atlas, cells = cat.select(
    "SELECT experiment_id, local_row FROM bxcat.cells WHERE donor_id = ?",
    ["HealthyDonor2"],
)
cat.snapshots()                                # one per register and remove
Catalogue("atlas.ducklake", snapshot=2)        # an older state, read-only
```

The catalogue is an index: it copies gene ids and harmonised cell columns and
never touches your experiments. A `.ducklake` file takes one writing process
or many read-only ones (`read_only=True`). For a team, put the metadata in
Postgres and the rest on S3.
The
[catalogue vignette](https://bixverse.github.io/bxatlas-rs/vignettes/atlas_with_catalogue/)
walks through all of it.

## Choices at ingest

Three things are fixed when an experiment is written:

- **Gene ids.** Genes are matched across experiments by unversioned Ensembl
  id (`gene_id_column`, the var index by default). Versions are stripped.
  Symbols ingest fine, but experiments then share only identical strings, and
  `Atlas` warns when an experiment shares no gene with the rest.
- **Raw counts.** `raw_slot` picks `X`, `raw` or `layers.counts`. Counts are
  stored as integers; log-CPM is derived on read.
- **Cell order.** It changes speed, never results. Reads fetch runs of
  neighbouring cells, so store together what you'll select together. `None`
  keeps the file order, a list of obs columns sorts by them (cell type, then
  sample), `"auto"` clusters by expression (HVG, PCA, k-means) for unlabelled
  data, and an integer array is your own permutation.

`cells_per_shard` sets the unit a reader opens. 10k to 50k cells is the
sensible range on S3; the right value is not measured yet.

## How methods treat genes

Experiments measure different genes, and every method says what it does
about it:

| Method | Gene space |
|---|---|
| `mann_whitney` | union, then only genes every experiment behind either group measured; FDR over those |
| `aucell` | each experiment on its own genes; a set gene an experiment lacks is dropped there |
| `hvg` | each experiment on its own genes, returned long |
| `pseudobulk` | union; samples never pool experiments; check `Atlas.presence` |

Costs before you click: `hvg` reads every experiment's gene-major copy in
full, whatever the selection. DGE holds both groups in memory. Obs is fetched
whole, once per atlas.

## S3

`s3://bucket/prefix` urls take credentials and region from the standard
`AWS_*` environment variables. With an SSO profile, export them first:

```bash
eval "$(aws configure export-credentials --format env)"
export AWS_REGION=eu-west-2
```

Reads default to the `remote` settings, which suit a laptop. On EC2 in the
bucket's region switch to `in_region`, with `BXATLAS_READ_SETTINGS=in_region`
or `bxatlas.set_read_settings("in_region")` (the call wins over the
variable). A setting pairs the requests in flight with the gap below which
nearby chunks share one request; `max_requests` and `coalesce_gap` (or
`BXATLAS_MAX_REQUESTS`, `BXATLAS_COALESCE_GAP`) override either.

## Development

```bash
cargo build && cargo test --features order,methods
cargo fmt --check && cargo clippy --features order,methods --all-targets -- -D warnings

cd python
uv run maturin develop --release
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run ty check
```

Where things are going: `dev/roadmap.md` for methods and interface,
`dev/design-proposal.md` for the storage format. Agents and humans working on
the repo: read `AGENTS.md` first.
