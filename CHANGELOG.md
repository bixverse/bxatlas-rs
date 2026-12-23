# News

Changes to the `bxatlas-rs` crate and the `bxatlas` Python package.

## 0.0.1

First pre-release. The on-disk layout can still change, so expect re-ingests.

- Ingest h5ad files and local bixverse stores into experiments, locally or for
  S3 (manifest version 1). Experiments written by earlier builds need a
  re-ingest.
- Read many experiments as one `Atlas` over the union of their genes, and
  materialise a selection into a local bixverse store.
- One-pass Mann-Whitney DGE, AUCell, HVG and pseudobulk on an atlas.
- DuckLake catalogue (`bxatlas.catalogue`): register experiments, select cells
  by SQL, pin snapshots.
