# Handover: atlas methods, then random cell access

Branch `worktree-zippy-sprouting-perlis`, 4 commits on `feat-roadmap-cleanup`,
fast-forwards. Local `main` is only `repo init`; `feat-roadmap-cleanup` is the
parent.

## State

- `dev/roadmap.md`: methods on top of the atlas, interface, phases, open
  questions. Read it first.
- Built: `Atlas.obs/var/presence/gene_index/io_stats`, `bxatlas.methods`
  (`mann_whitney`, `aucell`, `hvg`, `pseudobulk`) over `src/methods.rs`
  behind the `methods` feature. README, vignette
  `python/docs/vignettes/pbmc_two_batches.py`. 33 Python and 27 Rust tests
  pass.
- `40d3961` restores `MANIFEST_VERSION = 3`, which `cb8a9f9` had set to 1
  (broke three tests and the S3 atlas). Gregor to confirm it was accidental.
- All four methods ran against `s3://cosyne-public-processed-data/gbm/bxatlas/`
  (laptop, not a benchmark; numbers in the roadmap). Credentials:
  `eval "$(aws configure export-credentials --format env)"`,
  `AWS_REGION=eu-west-2`.

## Open decisions (Gregor)

1. Experiment naming: new API uses the short name, `materialise` the url.
2. DGE normalisation across panels (roadmap question 1).

## Next: random cell access

Measured: 20k random cells of dejong2026 (2 % of 972k, 98 shards of 10k)
fetched 2.95 GB of its 3.28 GB of shards. Not a bug, the arithmetic of
`CELL_COALESCE_GAP = 1 MiB` in `src/remote.rs`: about 3.4 KB per cell, so a 2 %
sample leaves a mean gap of about 49 cells, 165 KB, and a gap only stays open
past about 310 unselected cells, (0.98)^310 = 0.2 % of gaps. Every span merges
into the whole shard. `benchmarks/run.py` already has `rand_0.1`, `rand_1`
and `rand_10`; design question 11 saw the same at 73x the needed bytes.

The right gap depends on the link: fetching a gap pays off while its transfer
time is below the cost of another request, so it scales with per-stream
bandwidth times latency. 1 MiB was tuned on MinIO. Options under discussion,
none measured:

1. Make the cell gap a parameter and sweep it (0, 16 KB, 64 KB, 256 KB,
   1 MiB) on `rand_0.1/1/10` and a cell type selection, on the laptop and on
   EC2 in eu-west-2. Settles whether over-fetch costs time where it matters.
2. Pick the gap from a cost model (request cost against byte cost) instead of
   a constant, fed by the sweep or by throughput the reader observes.
3. A subsample helper that draws whole blocks of neighbouring selected cells
   rather than single cells. Fewer spans for the same n; bias depends on cell
   order, needs checking against uniform sampling on DGE and AUCell results.
4. A local chunk cache for long-lived (GUI) processes, so repeated
   selections on one experiment fetch once.

Start with 1: the others need its numbers. Announce timing runs per
`AGENTS.md`.
