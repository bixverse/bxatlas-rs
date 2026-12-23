# Guide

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
cat.snapshots()  # one per register and remove
Catalogue("atlas.ducklake", snapshot=2)  # an older state, read-only
```

The catalogue is an index: it copies gene ids and harmonised cell columns and
never touches your experiments. A `.ducklake` file takes one writing process
or many read-only ones (`read_only=True`). For a team, put the metadata in
Postgres and the rest on S3.
The [vignette](vignettes/atlas_with_catalogue.ipynb) walks through all of it.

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
