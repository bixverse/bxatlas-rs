# bxatlas

!!! warning "Pre-release"

    The API and the on-disk layout can still change between versions. Expect to
    re-ingest, and keep your source files.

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

## Where to go next

- [Two PBMC batches as an atlas](vignettes/pbmc_two_batches.ipynb): the whole
  loop on public data, ingest to materialise.
- [An atlas with a DuckLake catalogue](vignettes/atlas_with_catalogue.ipynb):
  register, select by SQL, pin snapshots. S3 and Postgres setup included.
- [Guide](guide.md): what's fixed at ingest, how methods treat genes, S3.
