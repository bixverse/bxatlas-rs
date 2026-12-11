# Benchmark: random cell reads, request cap and coalescing gap, laptop and EC2, dejong2026 snRNA

Random cell subsets fetched whole shards: a 1 MiB coalescing gap and up to
1024 GETs in flight. This note covers the stage split that showed it, the
request cap and gap sweeps behind the `ReadSettings` presets (`REMOTE`,
`IN_REGION`), a negative result on hedged requests, and DGE and AUCell timed
on top of the new reader.

## Setup

- Data: `s3://cosyne-public-processed-data/gbm/bxatlas/experiments/dejong2026_snrna`,
  972,533 cells, 36,407 genes, 98 shards of 10k cells (about 33 MB each),
  cells in ingest order (cell types are contiguous runs). Shard tails
  (chunk offsets, library sizes, checksums) are 240 KB per shard, 24 B per
  cell.
- Laptop: Apple M1 Max, 10 cores, 64 GB, macOS 26.6.2, home connection to
  eu-west-2, about 25 MB/s.
- EC2: `t2.2xlarge`, eu-west-2, Intel Xeon E5-2686 v4 at 2.3 GHz, 8 vCPUs,
  31 GiB, Ubuntu 22.04.5, kernel 6.8.0-1073-aws, instance role credentials.
  Burstable CPU and "moderate" networking: about 108 to 118 MB/s from S3.
  Not the `r5.2xlarge` of `dev/bench-2026-12-03-dejong-s3-ec2.md`, so its
  numbers do not compare with that note.
- Code: bxatlas `a8e5b74` (presets) against `7575cab` (original reader:
  1 MiB gap, no cap), `bixverse-sc-data` 0.14.0, `object_store` 0.14.2.
- Harness: a Rust example calling `Experiment::read_cells` (or the atlas
  methods) once per fresh process, cold client. Stage splits come from
  temporary timing inside `read_cells`, not committed. Requests and bytes
  from `Experiment.io_stats`, so they include the manifest and shard
  indices.
- Repeats: 3 per point on EC2 (arms interleaved), medians. The laptop rows
  are 1 to 3 runs on a link whose speed varied between windows; read them as
  rough. Laptop timing windows were announced to the other sessions on the
  machine; no overlap.

Workloads, all on dejong2026 (972,533 cells):

| workload | cells | % | layout |
|---|---|---|---|
| `rand_0.1` | 972 | 0.1 | uniform random, seed 42, as `benchmarks/run.py` |
| `rand_1` | 9,725 | 1.0 | uniform random |
| `rand_10` | 97,253 | 10.0 | uniform random |
| `hypoxic` | 66,008 | 6.8 | `author_cell_type == "Hypoxic"`, 46,747 runs over 87 shards |
| `t_nk` | 11,085 | 1.1 | `cell_type_l1 == "t_nk"`, one run over 3 shards |

## Before: where the time went (laptop, original reader, 1 run)

| workload | read s | index MB | data MB | data GETs | decode + gather s |
|---|---|---|---|---|---|
| `rand_0.1` | 17.7 | 22.3 | 127 | 694 | 0.04 |
| `rand_1` | 100.7 | 22.3 | 2329 | 700 | 0.11 |
| `hypoxic` | 76.0 | 19.8 | 2022 | 498 | 0.40 |
| `t_nk` | 1.4 | 0.7 | 27 | 6 | 0.07 |
| `rand_10` | 115.8 | 22.3 | 3100 | 438 | 0.62 |

Fetch was the whole cost. `rand_1` needs about 31 MB of cells and fetched
2.3 GB.

## Request cap (laptop, `rand_0.1`, gap 0, 3 runs)

With the gap at 0 the cells are 3.2 MB, yet the original reader took 17.6 s
and `rand_1` failed on TCP connect timeouts: up to 16 shards x 64 GETs start
at once from a cold process.

| GETs in flight | fetch s | GETs over 1 s |
|---|---|---|
| 16 | 3.5, 6.5, 3.2 | 0, 10, 0 |
| 32 | 1.68, 1.64, 1.67 | 0 |
| 64 | 11.4, 11.3, 29.7 | 6 to 80 |
| 128 | 36, 76, 33 | 100 to 150 |
| no cap | 15, 15, 28 | 84 to 215 |

At 32 the fetch equals 972 GETs x 52 ms / 32: clean and latency-bound. Above
about 40 connections the laptop path stalls single GETs for seconds.

## Gap and cap on EC2 (median of 3, read s)

Columns are gap / requests in flight.

| workload | 0 / 256 | 8 KiB / 256 | 16 KiB / 128 | 16 KiB / 256 | 32 KiB / 256 | 64 KiB / 128 | 128 KiB / 128 |
|---|---|---|---|---|---|---|---|
| `rand_0.1` | 0.59 | 0.60 | 0.61 | 0.62 | 0.60 | 0.62 | 0.67 |
| `rand_1` | 1.56 | 1.49 | 2.28 | 1.50 | 1.46 | 2.05 | 2.92 |
| `hypoxic` | 6.72 | 5.56 | 6.44 | 5.65 | 6.78 | 9.09 | 10.90 |
| `t_nk` | 0.50 | 0.51 | 0.50 | 0.51 | 0.50 | 0.50 | 0.50 |
| `rand_10` | 10.96 | 8.92 | 11.95 | 7.72 | 13.36 | 17.89 | 23.83 |

`rand_10` in full, read s and what it fetched:

| gap | cap 64 | cap 128 | cap 256 | data MB | data GETs |
|---|---|---|---|---|---|
| 0 | 35.7 | 19.1 | 11.0 | 310 | 87,383 |
| 8 KiB | 28.1 | 15.3 | 8.9 | 399 | 67,113 |
| 16 KiB | 21.6 | 12.0 | 7.7 | 594 | 50,039 |
| 32 KiB | 14.3 | 11.7 | 13.4 | 1056 | 29,618 |
| 64 KiB | 17.7 | 17.9 | 19.1 | 1834 | 11,946 |
| 128 KiB | 24.0 | 23.8 | 24.7 | 2610 | 2,870 |

Fetching a gap pays while it costs less than a request slot, so the best gap
is about bandwidth x latency / requests in flight. Above 32 KiB the instance
link is the limit: GET p99 climbs from 0.05 to 1 to 3.6 s, and a higher cap
only lengthens the queue. At 16 KiB and below requests are the limit and the
cap keeps paying. 16 KiB at 256 is within 3 % of the best cell on every
workload. Cap 512 was not tried.

## The presets

`ReadSettings::REMOTE` is 64 KiB at 32 requests (default), `IN_REGION`
16 KiB at 256. MB includes about 22 MB of shard indices on every random read.

Laptop, `REMOTE` against the original reader:

| workload | cells | original s | `REMOTE` s | MB original | MB `REMOTE` |
|---|---|---|---|---|---|
| `t_nk` | 11,085 | 1.4 | 1.4 | 28 | 28 |
| `rand_0.1` | 972 | 17.7 | 4.0, 4.4 | 150 | 26 |
| `rand_1` | 9,725 | 100.7 | 25.1, 26.6 | 2351 | 114 |
| `hypoxic` | 66,008 | 76.0 | 37.0, 37.8 | 2042 | 806 |
| `rand_10` | 97,253 | 115.8 | 79.9, 102.1 | 3122 | 1856 |

EC2, `IN_REGION` against the original reader, median of 3:

| workload | cells | original s | `IN_REGION` s | speed-up | MB original | MB `IN_REGION` |
|---|---|---|---|---|---|---|
| `t_nk` | 11,085 | 0.51 | 0.51 | 1.0x | 28 | 28 |
| `rand_0.1` | 972 | 1.75 | 0.62 | 2.8x | 150 | 25 |
| `rand_1` | 9,725 | 20.4 | 1.50 | 13.6x | 2351 | 57 |
| `hypoxic` | 66,008 | 18.9 | 5.65 | 3.3x | 2042 | 393 |
| `rand_10` | 97,253 | 29.0 | 7.72 | 3.8x | 3122 | 616 |

## Hedged requests: no gain, not kept

A GET still running after 1 s got a second copy (separate budget of 8), first
to return wins. Laptop, cap 32, 3 runs interleaved:

| workload | no hedge s | hedge s | hedges sent |
|---|---|---|---|
| `rand_1` | 36.2, 28.1, 21.0 | 92.7, 54.1, 111.9 | 159 to 374 |
| `hypoxic` | 43.5, 92.7, 35.6 | 111.8, 35.3, 32.1 | 117 to 522 |
| `rand_10` | 88.7, 84.0, 60.5 | 66.5, 51.1, 49.0 | 118 to 218 |

The laptop stalls are in connection setup (connect timeouts in the errors),
and a hedge needs a new connection. With `AWS_CONNECT_TIMEOUT=1s` as well,
every run failed after 10 connect retries. On EC2 (one run per arm, caps
32 to 256, 64 KiB gap) hedging sent 0 to 258 hedges and moved read times by
up to 10 % either way, no consistent gain. A 1 s connect timeout alone cut the
laptop `rand_1` fetch from about 22 to 16 to 19 s; it stays an
`object_store` setting (`AWS_CONNECT_TIMEOUT`), not code.

## DGE and AUCell on contiguous groups (median of 3, s)

Laptop with `REMOTE`, EC2 with `IN_REGION`. "Read" is a plain
`Atlas::read_cells` of the same cells. DGE is `methods::mann_whitney`
(min proportion 0.05, two-sided); AUCell is `methods::aucell` with 10 sets of
50 genes, recovery AUC.

| case | cells | MB | laptop | EC2 |
|---|---|---|---|---|
| DGE `t_nk` vs `endothelial` | 22,103 | 63 | 5.6 | 3.8 |
| read, same cells | | | 4.7 | 1.5 |
| DGE `myeloid` vs `oligodendrocyte` | 282,934 | 718 | 37.8 | 37.9 |
| read, same cells | | | 28.9 | 14.6 |
| AUCell `t_nk` | 11,085 | 28 | 1.6 | 0.68 |
| read, same cells | | | 2.0 | 0.78 |
| AUCell `myeloid` | 97,398 | 228 | 11.9 | 4.7 |
| read, same cells | | | 10.6 | 4.9 |

- AUCell costs one read on both machines. It reads each experiment directly
  and skips the atlas remap and copy, hence slightly under the plain read.
- DGE reads, then tests, with no overlap. The test adds about 1 s (small)
  and 9 s (large) on the laptop, 2.3 and 23 s on the t2. The large DGE ties
  at 38 s: EC2 downloads twice as fast and computes over twice as slowly.
- The large contiguous read on EC2 is not network-bound. Split, direct
  `Experiment::read_cells`, 2 runs: index 0.1 s, fetch 6.0 to 6.2 s for
  710 MB (118 MB/s, line rate), then 4.3 s of CPU after the download, mostly
  on one of 8 cores per `vmstat` (negligible steal). Decode and gather run
  serially across shards in `read_cells`; how the 4.3 s splits between them
  was not timed. Through the atlas the same read takes 14.6 s, from a
  different binary, so the atlas remap and copy cost about 4 s; indicative.

## Caveats

- The laptop link varied by up to 2.6x between runs of one arm within a
  window. Laptop numbers carry the setup, not two significant figures.
- One instance type. The cost model says the best gap grows with bandwidth,
  so a 10 to 25 Gbps instance probably wants a larger gap than `IN_REGION`.
  Unmeasured.
- The t2's CPU is burstable and slow per core; the DGE compute times are
  pessimistic for a compute-class instance.
- S3 documents about 5,500 GETs/s per prefix. `rand_10` at 16 KiB makes
  50k GETs in a 5.6 s fetch, about 9,000/s; no `SlowDown` errors were seen,
  but a higher cap or a bigger instance may hit it.

## Next

1. Decode shards in parallel, and each as its bytes arrive, then remeasure
   the large contiguous read and the large DGE on EC2.
2. Trim the shard index: cell reads need offsets and checksums, not the
   library sizes (a third of the 240 KB tail). Without an extra round trip
   that needs section positions in the manifest, a format change.
3. A run on a higher-bandwidth instance to check `IN_REGION` there.
