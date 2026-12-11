# Roadmap: methods on top of the atlas

Status: draft, 2026-12-10. Companion to `design-proposal.md`, which owns the
storage format. This file owns what people do with an opened atlas: browse
metadata, select cells, run one-off analyses remotely, and materialise for
repeat analysis. Edit it in place as decisions land.

## 1. Principles

- **One object, plain functions.** `bxatlas.Atlas` is the handle (urls in, or
  `Catalogue.atlas()` / `Catalogue.select()`). It answers metadata questions
  and reads counts. Analyses are functions in `bxatlas.methods` that take an
  atlas, cells and plain parameters. No method classes, no result classes.
- **GUI-ready by construction.** Inputs are dense cell indices (`np.ndarray`),
  gene ids (unversioned Ensembl strings) and scalars; outputs are polars
  frames, plus a scipy sparse matrix where the result is a matrix. Everything
  crosses a process boundary as Arrow without a custom serialiser.
- **Upstream does the numerics.** Every method calls the bixverse-sc function
  generic over `SingleCellReading`, which `Atlas` and `Experiment` implement.
  bxatlas only decides which reader and which gene space a method runs on.
- **Remote for one pass, materialise for many.** A method that reads the data
  once (DGE, AUCell, pseudobulk, HVG) runs against the bucket. Anything that
  iterates (PCA, kNN, clustering, integration) runs on a materialised local
  store in bixverse. bxatlas does not grow a second analysis stack.
- **"Not measured" is never zero.** Experiments measure different genes. Each
  method states how it treats a gene an experiment did not measure (table in
  section 3). Default: test or score only on genes every contributing
  experiment measured.

## 2. Interface

```python
import bxatlas as bx
from bxatlas import methods

atlas = bx.Atlas(["s3://bucket/atlas/exp_a", "s3://bucket/atlas/exp_b"])

atlas.experiments            # url, n_cells, n_genes, first_cell, obs_xxh3
atlas.genes                  # union gene table, row j is union gene j
atlas.obs("exp_a", columns=["cell_type"])   # leads with dense `cell`
atlas.obs(columns=["cell_type", "sample"])  # every experiment, stacked
atlas.var("exp_a")           # that experiment's var, local gene order
atlas.gene_index(["ENSG00000010610", ...])  # gene ids -> union indices

cells = atlas.obs(columns=["cell_type"]).filter(pl.col("cell_type") == "T")["cell"]

counts = atlas.read_cells(cells)            # CSR, union genes
bx.materialise(atlas, cells, "t_cells/")    # local bixverse store

methods.mann_whitney(atlas, cells_a, cells_b)          # per-gene frame
methods.aucell(atlas, {"ifn": [...], "cycling": [...]}, cells)
methods.hvg(atlas, cells)                              # per experiment, long
methods.pseudobulk(atlas, cells, groups)               # groups x genes
```

Experiments are named by the last path component of their url, or by
position. Obs and var are fetched once per experiment, checked against their
manifest hash and cached on the atlas, so a GUI session pays for each table
once.

**Feature flag.** The Rust crate gets a `methods` feature (pulls in
`bixverse-sc`, already optional behind `order`). The Python wheel is always
built with it: a Python-side flag would only add an import error path for no
saved dependency.

## 3. Methods

| Method | Upstream | Reader and reads | Gene space | Status |
|---|---|---|---|---|
| Mann-Whitney DGE, two groups | `calculate_dge_grps_mann_whitney` | `Atlas`, cell-major: the cells of both groups | union, then kept only where every experiment behind either group measured the gene; FDR recomputed over what is kept | this branch |
| AUCell | `calculate_aucell_streaming` | each `Experiment`, cell-major: the selected cells | local: each cell is ranked among the genes its experiment measured; a set gene an experiment lacks is dropped for that experiment | this branch |
| HVG per experiment | `get_hvg_vst` | each `Experiment`, gene-major: every gene, whole `genes.bx` | local, returned long with `gene_id` | this branch |
| Pseudobulk by a column | `get_pseudo_bulked_counts_sparse` | `Atlas`, cell-major: the selected cells | union, plus a presence table; groups never cross experiments | this branch |
| One vs rest markers | `calculate_dge_one_vs_rest_mann_whitney` | `Atlas`, cell-major | as two-group DGE | next |
| Module scoring, VISION | `module_scoring`, `vision` | as AUCell | local | later |
| Gene summaries (nnz, mean, var per experiment, per cell type) | none, new | at ingest, stored next to `var.parquet` | local | later, needs a format change |

Costs worth knowing before a GUI exposes a button:

- HVG reads every byte of `genes.bx` per experiment (gene-major, the cell
  selection is a filter, not a range). On the GBM atlas that is about 2.3 GB
  for dejong2026 alone. Precomputed gene summaries at ingest would make the
  whole-experiment case free; subsets still pay.
- Random subsets are expensive. On the GBM atlas (laptop over the
  internet, 2026-12-10, not a benchmark) 20k random dejong2026 cells, 2 %
  of it, fetched 2.95 GB of its 3.28 GB of shards, and AUCell on them took
  as long as the plain read (119 s against 106 s). Coalescing gaps drag in
  the neighbours. A GUI should subsample within a cell type or sample that
  the cell order keeps together, not uniformly.
- DGE and AUCell hold the selected cells in memory (AUCell streams in 50k-cell
  batches, DGE does not). Large groups should be subsampled; a `max_cells`
  argument is cheap to add if needed.
- Pseudobulk reads one group at a time, so a request round per group.
  Many small groups on S3 will be latency-bound; unmeasured.
- Obs is fetched whole: 83 MB for dejong2026. Column projection by range
  reads is possible (parquet footer plus column chunks) but loses the xxh3
  check over the object. Open question 3.

## 4. Phases

1. **This branch.** Interface in section 2, the four "this branch" methods,
   tests on a local two-experiment PBMC atlas, a README and a vignette that
   ingests the two-batch PBMC data, then a run against the GBM atlas on S3.
2. **Markers and scoring.** One vs rest DGE, module scoring. Same pattern,
   no new plumbing.
3. **Gene summaries at ingest.** Per experiment `gene_stats.parquet` (nnz,
   mean, variance, VST standardised variance), listed in the manifest. Needs
   a manifest version bump, see `AGENTS.md` on format changes.
4. **Server shape.** Only once a GUI exists: whether a long-lived process
   keeps atlases open (shard indices are cached per `Experiment`, so a warm
   atlas saves the tail reads), and how a request is cancelled mid-read.
5. **R.** Same functions through bixverse once the Python surface settles.

## 5. Open questions

1. DGE normalisation across experiments: log-CPM uses library sizes over each
   experiment's native genes (design proposal question 4). Two experiments
   with different gene panels then differ in scale before any biology.
2. Should pseudobulk groups be allowed to cross experiments? Current answer
   no: the group key is always `(experiment, label)`.
3. Obs column projection over range reads, against the whole-object hash.
4. HVG on a subset of a large experiment: gene-major reads the whole
   `genes.bx`; a cell-major path would read only the selected cells but
   upstream has none. Unmeasured which is cheaper at which subset size.
5. Experiment naming. `Atlas.obs`, `presence` and the methods name an
   experiment by the last component of its url (`name`); `materialise`
   still writes the full url into `obs.parquet` and `presence.parquet`.
   Pick one before a GUI depends on either.
6. AUCell `max_rank` defaults to 5 % of the genes a reader has, so it differs
   between experiments of different panel size. Fine for ranking within a
   cell, but scores are not strictly comparable across panels.
