[![PyPI](https://img.shields.io/pypi/v/bxatlas.svg)](https://pypi.org/project/bxatlas/)
[![Docs](https://img.shields.io/badge/docs-latest-blue.svg)](https://bixverse.github.io/bxatlas-rs/)
[![CI](https://github.com/bixverse/bxatlas-rs/actions/workflows/python-test.yml/badge.svg)](https://github.com/bixverse/bxatlas-rs/actions/workflows/python-test.yml)

# bxatlas

> **Pre-release.** The API and the on-disk layout can still change between
> versions. Expect to re-ingest, and keep your source files.

Atlas-scale, cloud-first storage for single cell counts, in Rust
([`bxatlas-rs`](https://github.com/bixverse/bxatlas-rs)). Tens of millions of
cells across many datasets on S3: select remotely, analyse in place when one
pass is enough, materialise locally when it isn't.

## Install

```bash
uv pip install bxatlas                # ingest, read, analyse, materialise
uv pip install "bxatlas[catalogue]"   # plus the DuckLake catalogue
uv pip install "bxatlas[bixverse]"    # plus ingest from a bixverse store
```

## Use

```python
import bxatlas
from bxatlas import methods
from bxatlas.catalogue import Catalogue

bxatlas.ingest_h5ad("pbmc3k.h5ad", "/data/atlas/pbmc3k", cells_per_shard=10_000)

cat = Catalogue("atlas.ducklake", "catalogue_data")
cat.register("/data/atlas/pbmc3k", obs_columns={"donor_id": "Individual"})

atlas, cells = cat.select(
    "SELECT experiment_id, local_row FROM bxcat.cells WHERE donor_id = ?",
    ["HealthyDonor2"],
)
hvg = methods.hvg(atlas, cells)
bxatlas.materialise(atlas, cells, "donor_2/")
```

Two vignettes run on public PBMC data:
[two batches as an atlas](https://bixverse.github.io/bxatlas-rs/vignettes/pbmc_two_batches/)
and
[an atlas with a catalogue](https://bixverse.github.io/bxatlas-rs/vignettes/atlas_with_catalogue/),
S3 and Postgres setup included.
