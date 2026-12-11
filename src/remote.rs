//! Read cells of an experiment from object storage (or a local directory)
//! through range requests.
//!
//! Opening fetches `manifest.json` and nothing else. The first read that
//! touches a shard fetches its header and tail (two ranged GETs) and keeps the
//! chunk offsets. A read then fetches the chunks it needs, nearby ranges
//! merged and long spans split (see [`get_ranges_split`]), and decodes them
//! with the bixverse codec. Every request and the bytes it returned are
//! counted, see [`IoStats`]. The API is synchronous; a process-wide tokio
//! runtime drives the requests, as many at once as [`ReadSettings`] allows.

use bixverse_sc_data::prelude::*;
use bixverse_sc_data::store::chunk_index::StoreChunkIndex;
use bixverse_sc_data::store::reader::StoreDims;
use bixverse_sc_data::store::v5::V5_HEADER_LEN;
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt, stream};
use indexmap::IndexSet;
use num_traits::FromPrimitive;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::errors::BxAtlasError;
use crate::ingest::RNA;
use crate::manifest::{MANIFEST_FILE, Manifest, Table};

////////////
// Consts //
////////////

/// Shards fetched at the same time, each with up to [`GET_CONCURRENCY`] GETs
/// of its own. Not tuned.
const SHARD_CONCURRENCY: usize = 16;

/// Longest GET; longer merged spans are split so they stream in parallel.
const MAX_GET: u64 = 8 * 1024 * 1024;

/// GETs queued per object; [`ReadSettings::max_requests`] bounds how many
/// run.
const GET_CONCURRENCY: usize = 64;

///////////
// Types //
///////////

/// Genes fetched ahead, and the fetch behind them.
type GeneReadahead = (
    Vec<usize>,
    tokio::task::JoinHandle<Result<Vec<Bytes>, BxAtlasError>>,
);

/////////////
// RUNTIME //
/////////////

/// Drives the requests behind the synchronous API, shared by every
/// experiment in the process: one worker pool, not one per experiment.
static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();

/// The shared runtime, built on first use.
///
/// ### Returns
///
/// The runtime, or the IO error from building it.
fn runtime() -> Result<&'static tokio::runtime::Runtime, BxAtlasError> {
    if let Some(rt) = RUNTIME.get() {
        return Ok(rt);
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    // a concurrent first call may have won; its runtime is as good
    let _ = RUNTIME.set(rt);
    Ok(RUNTIME.get().expect("set above"))
}

/// The settings in force and the semaphore that bounds GETs by them, shared
/// by every experiment: an atlas reads its experiments in parallel, so a
/// per-read limit would multiply.
type Active = (ReadSettings, Arc<tokio::sync::Semaphore>);

/// The active settings, `None` until the first read or
/// [`set_read_settings`].
static SETTINGS: Mutex<Option<Active>> = Mutex::new(None);

/// Set how reads talk to object storage, for the whole process.
///
/// Takes precedence over the environment, see [`ReadSettings`]. GETs already
/// running finish under the old settings.
///
/// ### Params
///
/// * `settings` - A preset such as [`ReadSettings::IN_REGION`], or your own
///
/// ### Returns
///
/// `Ok(())`, or [`BxAtlasError::InvalidArgument`] for `max_requests == 0`.
pub fn set_read_settings(settings: ReadSettings) -> Result<(), BxAtlasError> {
    *SETTINGS.lock().expect("settings lock") = Some(activate(settings)?);
    Ok(())
}

/// Check settings and size their semaphore.
///
/// ### Params
///
/// * `s` - The settings
///
/// ### Returns
///
/// The settings and semaphore, or [`BxAtlasError::InvalidArgument`] for
/// `max_requests == 0`.
fn activate(s: ReadSettings) -> Result<Active, BxAtlasError> {
    if s.max_requests == 0 {
        return Err(BxAtlasError::InvalidArgument(
            "max_requests must be at least 1".into(),
        ));
    }
    Ok((s, Arc::new(tokio::sync::Semaphore::new(s.max_requests))))
}

/// The active settings: those of [`set_read_settings`], else read from the
/// environment on first use.
///
/// ### Returns
///
/// The settings and their semaphore, or [`BxAtlasError::InvalidArgument`] for
/// an environment variable that does not parse.
fn active() -> Result<Active, BxAtlasError> {
    let mut cur = SETTINGS.lock().expect("settings lock");
    if cur.is_none() {
        *cur = Some(activate(ReadSettings::from_env()?)?);
    }
    Ok(cur.clone().expect("set above"))
}

/////////////
// Structs //
/////////////

/// How reads talk to object storage: one pair for the whole process, set with
/// [`set_read_settings`] or from the environment.
///
/// The two fields trade off. Fetching a gap between two chunk ranges pays
/// while it costs less than a request slot, so the best gap grows with
/// bandwidth times latency over `max_requests`. Pick a preset for where the
/// reader runs, or measure your own pair.
///
/// Without [`set_read_settings`], `BXATLAS_READ_SETTINGS` (`remote` or
/// `in_region`) picks the preset, [`Self::REMOTE`] if unset, and
/// `BXATLAS_MAX_REQUESTS` and `BXATLAS_COALESCE_GAP` override its fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadSettings {
    /// GETs in flight across the process, at least 1.
    pub max_requests: usize,
    /// Chunk ranges at most this many bytes apart share one GET.
    pub coalesce_gap: u64,
}

impl ReadSettings {
    /// Outside the bucket's region, e.g. a laptop. More than about 40 open
    /// connections from a laptop to S3 stall single GETs for seconds.
    pub const REMOTE: Self = Self {
        max_requests: 32,
        coalesce_gap: 64 * 1024,
    };

    /// EC2 in the bucket's region. Tuned on a t2.2xlarge (about 100 MB/s);
    /// an instance with more bandwidth may want a larger gap.
    pub const IN_REGION: Self = Self {
        max_requests: 256,
        coalesce_gap: 16 * 1024,
    };

    /// A preset by name.
    ///
    /// ### Params
    ///
    /// * `name` - `"remote"` or `"in_region"`
    ///
    /// ### Returns
    ///
    /// The preset, or [`BxAtlasError::InvalidArgument`] for another name.
    pub fn preset(name: &str) -> Result<Self, BxAtlasError> {
        match name {
            "remote" => Ok(Self::REMOTE),
            "in_region" => Ok(Self::IN_REGION),
            _ => Err(BxAtlasError::InvalidArgument(format!(
                "unknown read settings '{name}', expected 'remote' or 'in_region'"
            ))),
        }
    }

    /// The settings the environment asks for, see [`ReadSettings`].
    ///
    /// ### Returns
    ///
    /// The settings, or [`BxAtlasError::InvalidArgument`] for a variable that
    /// does not parse.
    fn from_env() -> Result<Self, BxAtlasError> {
        let var = |k: &str| std::env::var(k).ok();
        let number = |k: &str, v: String| {
            v.parse::<u64>().map_err(|_| {
                BxAtlasError::InvalidArgument(format!("{k}={v} is not a whole number"))
            })
        };
        let mut s = match var("BXATLAS_READ_SETTINGS") {
            Some(name) => Self::preset(&name)?,
            None => Self::REMOTE,
        };
        if let Some(v) = var("BXATLAS_MAX_REQUESTS") {
            s.max_requests = number("BXATLAS_MAX_REQUESTS", v)? as usize;
        }
        if let Some(v) = var("BXATLAS_COALESCE_GAP") {
            s.coalesce_gap = number("BXATLAS_COALESCE_GAP", v)?;
        }
        Ok(s)
    }
}

/// Requests made and bytes received by one [`Experiment`] since it was opened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoStats {
    /// Successful GET requests, the manifest included.
    pub requests: u64,
    /// Body bytes those requests returned, coalescing gaps included.
    pub bytes: u64,
}

/// Running [`IoStats`], shared with the readahead task.
#[derive(Default)]
struct IoCounters {
    /// Successful GET requests so far.
    requests: AtomicU64,
    /// Body bytes received so far.
    bytes: AtomicU64,
}

impl IoCounters {
    /// Count one successful GET.
    ///
    /// ### Params
    ///
    /// * `body` - What it returned
    fn add(&self, body: &Bytes) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(body.len() as u64, Ordering::Relaxed);
    }
}

/// An experiment opened for reading.
pub struct Experiment {
    /// Where the objects live.
    store: Arc<dyn ObjectStore>,
    /// Experiment root inside `store`.
    root: String,
    /// The parsed manifest.
    manifest: Manifest,
    /// Chunk offsets per shard of the `rna` measurement, filled on first use.
    shards: Vec<OnceLock<StoreChunkIndex>>,
    /// Chunk offsets of the gene store, filled on first use.
    genes: OnceLock<StoreChunkIndex>,
    /// Gene chunks fetched ahead of the next read: the genes and the pending
    /// fetch, see [`Self::read_gene_chunks`].
    readahead: Mutex<Option<GeneReadahead>>,
    /// The shared runtime, see [`runtime`].
    rt: &'static tokio::runtime::Runtime,
    /// Every GET so far, see [`Self::io_stats`].
    io: Arc<IoCounters>,
}

impl Drop for Experiment {
    fn drop(&mut self) {
        if let Some((_, h)) = self.readahead.get_mut().ok().and_then(Option::take) {
            h.abort();
        }
    }
}

impl Experiment {
    /// Open an experiment: fetch and validate its manifest.
    ///
    /// ### Params
    ///
    /// * `url` - `s3://bucket/prefix` (needs the `cloud` feature; credentials,
    ///   region and endpoint come from the usual `AWS_*` variables), or a local
    ///   directory, optionally as `file://`
    ///
    /// ### Returns
    ///
    /// The experiment, or an error for a missing or invalid manifest.
    pub fn open(url: &str) -> Result<Self, BxAtlasError> {
        active()?;
        let rt = runtime()?;
        let (store, root) = store_for(url)?;
        let path = object_path(&root, MANIFEST_FILE)?;
        let bytes = rt.block_on(async { store.get(&path).await?.bytes().await })?;
        let io = IoCounters::default();
        io.add(&bytes);
        let manifest = Manifest::from_json(&bytes)?;
        let n_shards = manifest.measurement(RNA)?.shards.len();
        Ok(Self {
            store,
            root,
            manifest,
            shards: (0..n_shards).map(|_| OnceLock::new()).collect(),
            genes: OnceLock::new(),
            readahead: Mutex::new(None),
            rt,
            io: Arc::new(io),
        })
    }

    /// Requests and bytes so far.
    ///
    /// ### Returns
    ///
    /// The counts since [`Self::open`], the manifest fetch included.
    pub fn io_stats(&self) -> IoStats {
        IoStats {
            requests: self.io.requests.load(Ordering::Relaxed),
            bytes: self.io.bytes.load(Ordering::Relaxed),
        }
    }

    /// The manifest.
    ///
    /// ### Returns
    ///
    /// The manifest as fetched at open.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Fetch a metadata table whole, checked against its manifest entry.
    ///
    /// ### Params
    ///
    /// * `table` - The entry, e.g. `manifest().obs`
    ///
    /// ### Returns
    ///
    /// The bytes, or [`BxAtlasError::ObjectMismatch`] when size or xxh3
    /// differ from the entry.
    pub fn read_table(&self, table: &Table) -> Result<Bytes, BxAtlasError> {
        let path = object_path(&self.root, &table.path)?;
        let bytes = self
            .rt
            .block_on(async { self.store.get(&path).await?.bytes().await })?;
        self.io.add(&bytes);
        let hash = format!("{:016x}", xxhash_rust::xxh3::xxh3_64(&bytes));
        if bytes.len() as u64 != table.size || hash != table.xxh3 {
            return Err(BxAtlasError::ObjectMismatch(table.path.clone()));
        }
        Ok(bytes)
    }

    /// Read cells into one CSR matrix.
    ///
    /// ### Params
    ///
    /// * `cells` - Global cell indices, in output row order; repeats allowed
    /// * `data_layer` - Which layer(s) to materialise
    ///
    /// ### Returns
    ///
    /// CSR of shape `(cells.len(), n_genes)`, raw counts in `data` (empty when
    /// not requested) and normalised counts in `data_2`. Errors on an index
    /// out of range, a missing shard, or a chunk that fails its checks.
    pub fn read_cells<T>(
        &self,
        cells: &[usize],
        data_layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<T, f32>, BxAtlasError>
    where
        T: BixverseNumeric + FromPrimitive,
    {
        let ms = self.manifest.measurement(RNA)?;
        let cps = ms.cells_per_shard;
        if let Some(&cell) = cells.iter().find(|&&c| c >= self.manifest.n_cells) {
            return Err(BxAtlasError::CellOutOfRange {
                cell,
                n_cells: self.manifest.n_cells,
            });
        }

        // (shard, sorted unique local cells) for every shard touched
        let mut wanted: Vec<usize> = cells.to_vec();
        wanted.sort_unstable();
        wanted.dedup();
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for c in wanted {
            match groups.last_mut() {
                Some((s, locals)) if *s == c / cps => locals.push(c % cps),
                _ => groups.push((c / cps, vec![c % cps])),
            }
        }

        self.load_indices(groups.iter().map(|(s, _)| *s))?;
        let fetched: Vec<Vec<Bytes>> = self.rt.block_on(
            stream::iter(
                groups
                    .iter()
                    .map(|(s, locals)| self.fetch_chunks(*s, locals)),
            )
            .buffered(SHARD_CONCURRENCY)
            .try_collect(),
        )?;

        let parts = groups
            .par_iter()
            .zip(&fetched)
            .map(|((s, locals), bytes)| {
                let slices: Vec<&[u8]> = bytes.iter().map(Bytes::as_ref).collect();
                self.index(*s)
                    .decode_cells::<T>(locals, &slices, data_layer)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let rows: Vec<(usize, usize)> = cells
            .iter()
            .map(|&c| {
                let g = groups
                    .binary_search_by_key(&(c / cps), |(s, _)| *s)
                    .expect("every requested shard has a group");
                let row = groups[g]
                    .1
                    .binary_search(&(c % cps))
                    .expect("every requested cell has a row");
                (g, row)
            })
            .collect();
        Ok(gather_rows(&rows, parts, ms.n_genes))
    }

    /// Fetch and parse the header and tail of every listed shard not yet
    /// loaded.
    ///
    /// ### Params
    ///
    /// * `shards` - Shard ids
    ///
    /// ### Returns
    ///
    /// `Ok(())` once all are loaded.
    fn load_indices(&self, shards: impl Iterator<Item = usize>) -> Result<(), BxAtlasError> {
        let missing: Vec<usize> = shards.filter(|&s| self.shards[s].get().is_none()).collect();
        let loaded: Vec<(usize, StoreChunkIndex)> = self.rt.block_on(
            stream::iter(missing.into_iter().map(|s| self.fetch_index(s)))
                .buffer_unordered(SHARD_CONCURRENCY)
                .try_collect(),
        )?;
        for (s, index) in loaded {
            // a concurrent read may have won the race with the same index
            let _ = self.shards[s].set(index);
        }
        Ok(())
    }

    /// Fetch a shard's header and tail.
    ///
    /// Two requests rather than one `get_ranges`: that would coalesce the two
    /// ranges into the whole shard when the chunks between them are small.
    ///
    /// ### Params
    ///
    /// * `s` - Shard id
    ///
    /// ### Returns
    ///
    /// The shard id and its chunk index.
    async fn fetch_index(&self, s: usize) -> Result<(usize, StoreChunkIndex), BxAtlasError> {
        let shard = &self.manifest.measurement(RNA)?.shards[s];
        let index = self
            .fetch_header_tail(&shard.path, shard.tail_start, shard.size)
            .await?;
        Ok((s, index))
    }

    /// Fetch the header and tail of a v5 object and index its chunks.
    ///
    /// ### Params
    ///
    /// * `rel` - Object path relative to the experiment root
    /// * `tail_start` - Where the tail starts, from the manifest
    /// * `size` - Object size, from the manifest
    ///
    /// ### Returns
    ///
    /// The chunk index.
    async fn fetch_header_tail(
        &self,
        rel: &str,
        tail_start: u64,
        size: u64,
    ) -> Result<StoreChunkIndex, BxAtlasError> {
        let path = object_path(&self.root, rel)?;
        let (head, tail) = futures::try_join!(
            self.counted_get_range(&path, 0..V5_HEADER_LEN as u64),
            self.counted_get_range(&path, tail_start..size),
        )?;
        Ok(StoreChunkIndex::from_header_tail(&head, &tail, tail_start)?)
    }

    /// Read genes from the gene-major copy into one CSC matrix.
    ///
    /// The gene store's header and tail are fetched on first use, then one
    /// ranged request batch per call.
    ///
    /// ### Params
    ///
    /// * `genes` - Gene indices, in output column order; repeats allowed
    /// * `cells_to_keep` - Cells to keep, in output row order, or `None` for
    ///   all cells
    /// * `data_layer` - Which layer(s) to materialise
    ///
    /// ### Returns
    ///
    /// CSC of shape `(cells, genes.len())`, or an error for an experiment
    /// without a gene store, a gene out of range or a chunk that fails its
    /// checks.
    pub fn read_genes<T>(
        &self,
        genes: &[usize],
        cells_to_keep: Option<&IndexSet<u32>>,
        data_layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<T, f32>, BxAtlasError>
    where
        T: BixverseNumeric + FromPrimitive,
    {
        let (index, bytes) = self.fetch_genes(genes, &[])?;
        let slices: Vec<&[u8]> = bytes.iter().map(Bytes::as_ref).collect();
        Ok(index.decode_genes(genes, &slices, cells_to_keep, data_layer)?)
    }

    /// Read genes from the gene-major copy as one chunk each, both layers,
    /// over all cells.
    ///
    /// Once these are fetched, the chunks of `next` are fetched in the
    /// background while the caller decodes and computes. A later call for
    /// exactly `next` takes them; any other call drops them.
    ///
    /// ### Params
    ///
    /// * `genes` - Gene indices, in output order; repeats allowed
    /// * `next` - Genes the caller expects to read next, empty for none
    ///
    /// ### Returns
    ///
    /// One chunk per entry of `genes`, or the errors of [`Self::read_genes`].
    pub fn read_gene_chunks(
        &self,
        genes: &[usize],
        next: &[usize],
    ) -> Result<Vec<CscGeneChunk>, BxAtlasError> {
        let (index, bytes) = self.fetch_genes(genes, next)?;
        let slices: Vec<&[u8]> = bytes.iter().map(Bytes::as_ref).collect();
        Ok(index.decode_gene_chunks(genes, &slices)?)
    }

    /// Fetch the chunks of some genes, loading the gene store's header and
    /// tail on first use, then start the readahead of `next`.
    ///
    /// ### Params
    ///
    /// * `genes` - Gene indices
    /// * `next` - See [`Self::read_gene_chunks`]
    ///
    /// ### Returns
    ///
    /// The gene store's index and one buffer per entry of `genes`, or an
    /// error for an experiment without a gene store or a gene out of range.
    fn fetch_genes(
        &self,
        genes: &[usize],
        next: &[usize],
    ) -> Result<(&StoreChunkIndex, Vec<Bytes>), BxAtlasError> {
        let ms = self.manifest.measurement(RNA)?;
        let Some(store) = ms.genes.as_ref() else {
            return Err(BxAtlasError::InvalidArgument(
                "experiment has no gene store; reingest it".into(),
            ));
        };
        if let Some(&g) = genes.iter().chain(next).find(|&&g| g >= ms.n_genes) {
            return Err(BxAtlasError::InvalidArgument(format!(
                "gene {g} out of range for {} genes",
                ms.n_genes
            )));
        }
        if self.genes.get().is_none() {
            let index = self.rt.block_on(self.fetch_header_tail(
                &store.path,
                store.tail_start,
                store.size,
            ))?;
            let _ = self.genes.set(index);
        }
        let index = self.genes.get().expect("set above");
        let ranges = |gs: &[usize]| {
            gs.iter()
                .map(|&g| index.chunk_range(g))
                .collect::<Result<Vec<_>, _>>()
        };
        let path = object_path(&self.root, &store.path)?;

        let ahead = self.readahead.lock().expect("readahead lock").take();
        let bytes = match ahead {
            Some((g, h)) if g == genes => self
                .rt
                .block_on(h)
                .map_err(|e| BxAtlasError::Io(std::io::Error::other(e)))??,
            other => {
                if let Some((_, h)) = other {
                    h.abort();
                }
                self.rt.block_on(get_ranges_split(
                    self.store.as_ref(),
                    &path,
                    &ranges(genes)?,
                    &self.io,
                ))?
            }
        };

        if !next.is_empty() {
            let (store, io, ranges) =
                (Arc::clone(&self.store), Arc::clone(&self.io), ranges(next)?);
            let h = self
                .rt
                .spawn(async move { get_ranges_split(store.as_ref(), &path, &ranges, &io).await });
            *self.readahead.lock().expect("readahead lock") = Some((next.to_vec(), h));
        }
        Ok((index, bytes))
    }

    /// Fetch the chunks of some cells of a loaded shard.
    ///
    /// ### Params
    ///
    /// * `s` - Shard id
    /// * `locals` - Cells within the shard
    ///
    /// ### Returns
    ///
    /// One buffer per cell, in the order of `locals`.
    async fn fetch_chunks(&self, s: usize, locals: &[usize]) -> Result<Vec<Bytes>, BxAtlasError> {
        let index = self.index(s);
        let ranges = locals
            .iter()
            .map(|&c| index.chunk_range(c))
            .collect::<Result<Vec<_>, _>>()?;
        let path = object_path(&self.root, &self.manifest.measurement(RNA)?.shards[s].path)?;
        get_ranges_split(self.store.as_ref(), &path, &ranges, &self.io).await
    }

    /// Fetch one byte range and count it in [`Self::io_stats`].
    ///
    /// ### Params
    ///
    /// * `path` - Object
    /// * `range` - Byte range
    ///
    /// ### Returns
    ///
    /// The bytes.
    async fn counted_get_range(
        &self,
        path: &ObjectPath,
        range: Range<u64>,
    ) -> Result<Bytes, BxAtlasError> {
        let _permit = active()?.1.acquire_owned().await.expect("never closed");
        let b = self.store.get_range(path, range).await?;
        self.io.add(&b);
        Ok(b)
    }

    /// The chunk index of a loaded shard.
    ///
    /// ### Params
    ///
    /// * `s` - Shard id, loaded by [`Self::load_indices`]
    ///
    /// ### Returns
    ///
    /// The index.
    fn index(&self, s: usize) -> &StoreChunkIndex {
        self.shards[s].get().expect("shard index loaded before use")
    }
}

/////////////
// Helpers //
/////////////

/// The object store and root for an experiment URL.
///
/// ### Params
///
/// * `url` - See [`Experiment::open`]
///
/// ### Returns
///
/// The store and the root path inside it.
fn store_for(url: &str) -> Result<(Arc<dyn ObjectStore>, String), BxAtlasError> {
    if let Some(rest) = url.strip_prefix("s3://") {
        let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
        #[cfg(feature = "cloud")]
        {
            let store = object_store::aws::AmazonS3Builder::from_env()
                .with_bucket_name(bucket)
                .build()?;
            return Ok((Arc::new(store), prefix.trim_matches('/').to_string()));
        }
        #[cfg(not(feature = "cloud"))]
        {
            let _ = (bucket, prefix);
            return Err(BxAtlasError::InvalidArgument(
                "s3:// needs bxatlas built with the `cloud` feature".into(),
            ));
        }
    }
    let dir = url.strip_prefix("file://").unwrap_or(url);
    let store = object_store::local::LocalFileSystem::new_with_prefix(dir)?;
    Ok((Arc::new(store), String::new()))
}

/// Object path of a file below the experiment root.
///
/// ### Params
///
/// * `root` - Experiment root, empty for the store root
/// * `rel` - Path relative to the root
///
/// ### Returns
///
/// The path.
fn object_path(root: &str, rel: &str) -> Result<ObjectPath, BxAtlasError> {
    let full = if root.is_empty() {
        rel.to_string()
    } else {
        format!("{root}/{rel}")
    };
    ObjectPath::parse(full).map_err(|e| BxAtlasError::ObjectStore(e.into()))
}

/// Rows per parallel block of [`gather_rows`].
const GATHER_BLOCK: usize = 4096;

/// Copy rows of decoded parts into one CSR matrix, blocks of rows in
/// parallel.
///
/// ### Params
///
/// * `rows` - `(part, row within part)` for every output row, in output order
/// * `parts` - Decoded CSR parts
/// * `n_genes` - Columns
///
/// ### Returns
///
/// The CSR; the only part itself, without a copy, when `rows` is every row
/// of a single part in order.
pub(crate) fn gather_rows<T>(
    rows: &[(usize, usize)],
    mut parts: Vec<CompressedSparseData2<T, f32>>,
    n_genes: usize,
) -> CompressedSparseData2<T, f32>
where
    T: BixverseNumeric,
{
    if parts.len() == 1
        && rows.len() == parts[0].indptr.len() - 1
        && rows.iter().enumerate().all(|(i, &r)| r == (0, i))
    {
        let mut p = parts.pop().expect("one part");
        p.shape = (rows.len(), n_genes);
        return p;
    }
    let mut indptr = Vec::with_capacity(rows.len() + 1);
    indptr.push(0u64);
    for &(part, row) in rows {
        let p = &parts[part];
        indptr.push(indptr[indptr.len() - 1] + p.indptr[row + 1] - p.indptr[row]);
    }
    let nnz = indptr[rows.len()] as usize;
    // zero-filled with calloc for the primitive types, then overwritten
    let mut indices = vec![0u32; nnz];
    copy_rows(&mut indices, rows, &indptr, &parts, |p| &p.indices);
    let mut data = Vec::new();
    if parts.iter().any(|p| !p.data.is_empty()) {
        data = vec![T::default(); nnz];
        copy_rows(&mut data, rows, &indptr, &parts, |p| &p.data);
    }
    let data_2 = parts.first().is_some_and(|p| p.data_2.is_some()).then(|| {
        let mut out = vec![0f32; nnz];
        copy_rows(&mut out, rows, &indptr, &parts, |p| {
            p.data_2.as_deref().expect("every part has the layer")
        });
        out
    });
    CompressedSparseData2 {
        data,
        indices,
        indptr,
        cs_type: CompressedSparseFormat::Csr,
        data_2,
        shape: (rows.len(), n_genes),
    }
}

/// Copy one array of every output row from its part into `out`, blocks of
/// [`GATHER_BLOCK`] rows in parallel.
///
/// ### Params
///
/// * `out` - Destination, `indptr[rows.len()]` long
/// * `rows` - See [`gather_rows`]
/// * `indptr` - Output row offsets
/// * `parts` - Decoded CSR parts
/// * `array` - The array of a part to copy from
fn copy_rows<P, E>(
    out: &mut [E],
    rows: &[(usize, usize)],
    indptr: &[u64],
    parts: &[CompressedSparseData2<P, f32>],
    array: impl Fn(&CompressedSparseData2<P, f32>) -> &[E] + Sync,
) where
    P: BixverseNumeric,
    E: Copy + Send + Sync,
{
    let mut blocks = Vec::with_capacity(rows.len().div_ceil(GATHER_BLOCK));
    let mut rest = out;
    for start in (0..rows.len()).step_by(GATHER_BLOCK) {
        let end = (start + GATHER_BLOCK).min(rows.len());
        let (block, tail) = rest.split_at_mut((indptr[end] - indptr[start]) as usize);
        blocks.push((start..end, block));
        rest = tail;
    }
    blocks.into_par_iter().for_each(|(span, block)| {
        let mut at = 0;
        for &(part, row) in &rows[span] {
            let p = &parts[part];
            let src = &array(p)[p.indptr[row] as usize..p.indptr[row + 1] as usize];
            block[at..at + src.len()].copy_from_slice(src);
            at += src.len();
        }
    });
}

/// Fetch byte ranges of one object: ranges at most
/// [`ReadSettings::coalesce_gap`] apart
/// share a span, and spans are cut into GETs of at most [`MAX_GET`].
///
/// ### Params
///
/// * `store` - The store
/// * `path` - The object
/// * `ranges` - Byte ranges, any order, may overlap
/// * `io` - Counts every GET
///
/// ### Returns
///
/// One buffer per range, in the order of `ranges`.
async fn get_ranges_split(
    store: &dyn ObjectStore,
    path: &ObjectPath,
    ranges: &[Range<u64>],
    io: &IoCounters,
) -> Result<Vec<Bytes>, BxAtlasError> {
    let (settings, requests) = active()?;
    let mut sorted: Vec<&Range<u64>> = ranges.iter().collect();
    sorted.sort_unstable_by_key(|r| r.start);
    let mut spans: Vec<Range<u64>> = Vec::new();
    for r in sorted {
        match spans.last_mut() {
            Some(s) if r.start <= s.end + settings.coalesce_gap => s.end = s.end.max(r.end),
            _ => spans.push(r.clone()),
        }
    }
    let gets: Vec<Range<u64>> = spans
        .iter()
        .flat_map(|s| {
            (s.start..s.end)
                .step_by(MAX_GET as usize)
                .map(|a| a..(a + MAX_GET).min(s.end))
        })
        .collect();
    // collected first: a lazy `map` here trips the `Send` check of a spawned
    // readahead
    let requests = &requests;
    let futs: Vec<_> = gets
        .iter()
        .map(|g| async move {
            let _permit = requests.acquire().await.expect("never closed");
            let b = store.get_range(path, g.clone()).await?;
            io.add(&b);
            Ok::<_, object_store::Error>(b)
        })
        .collect();
    let parts: Vec<Bytes> = stream::iter(futs)
        .buffered(GET_CONCURRENCY)
        .try_collect()
        .await?;

    // stitch the GETs of each span back together; spans of one GET stay as is
    let mut parts = parts.into_iter();
    let joined: Vec<Bytes> = spans
        .iter()
        .map(|s| {
            let n = (s.end - s.start).div_ceil(MAX_GET) as usize;
            if n == 1 {
                return parts.next().expect("one GET per span part");
            }
            let mut buf = Vec::with_capacity((s.end - s.start) as usize);
            for p in parts.by_ref().take(n) {
                buf.extend_from_slice(&p);
            }
            Bytes::from(buf)
        })
        .collect();
    Ok(ranges
        .iter()
        .map(|r| {
            let i = spans.partition_point(|s| s.start <= r.start) - 1;
            let at = spans[i].start;
            joined[i].slice((r.start - at) as usize..(r.end - at) as usize)
        })
        .collect())
}

///////////////////////
// SingleCellReading //
///////////////////////

/////////////
// Helpers //
/////////////

/// Map a bxatlas error into the upstream error type at the trait boundary.
///
/// ### Params
///
/// * `e` - The error
///
/// ### Returns
///
/// The upstream error, unchanged when it was one.
pub(crate) fn to_sc(e: BxAtlasError) -> ScDataErrors {
    match e {
        BxAtlasError::ScData(e) => e,
        e => ScDataErrors::BinaryIo(std::io::Error::other(e)),
    }
}

/// The block a streaming reader likely asks for after `genes`: the same
/// number of genes straight after, when `genes` is one ascending run.
///
/// ### Params
///
/// * `genes` - Genes just read
/// * `n_genes` - Genes in the store
///
/// ### Returns
///
/// The next block, clipped to the store; empty when `genes` is not a run.
pub(crate) fn next_block(genes: &[usize], n_genes: usize) -> Vec<usize> {
    match (genes.first(), genes.last()) {
        (Some(&a), Some(&b)) if genes.is_sorted() && b - a + 1 == genes.len() => {
            (b + 1..(b + 1 + genes.len()).min(n_genes)).collect()
        }
        _ => Vec::new(),
    }
}

/// Split a raw count CSR into cell chunks, the normalised layer derived as
/// log-CPM against `target`.
///
/// ### Params
///
/// * `csr` - Raw counts, one row per entry of `indices`
/// * `indices` - Original index of every row
/// * `target` - Log-CPM target
///
/// ### Returns
///
/// One chunk per row.
pub(crate) fn csr_to_chunks(
    csr: &CompressedSparseData2<u32, f32>,
    indices: &[usize],
    target: f32,
) -> Vec<CsrCellChunk> {
    indices
        .par_iter()
        .enumerate()
        .map(|(row, &cell)| {
            let span = csr.indptr[row] as usize..csr.indptr[row + 1] as usize;
            CsrCellChunk::from_data(
                &csr.data[span.clone()],
                &csr.indices[span],
                cell,
                target,
                true,
            )
        })
        .collect()
}

impl SingleCellReading for Experiment {
    /// Read cells as chunks; the normalised layer is derived with the store's
    /// target size.
    fn read_cells_parallel(&self, indices: &[usize]) -> Result<Vec<CsrCellChunk>, ScDataErrors> {
        let csr = self
            .read_cells::<u32>(indices, &DataLayerReturn::Raw)
            .map_err(to_sc)?;
        Ok(csr_to_chunks(
            &csr,
            indices,
            self.target_size().unwrap_or(0.0),
        ))
    }

    /// Read genes as chunks from the gene-major copy.
    fn read_gene_parallel(&self, indices: &[usize]) -> Result<Vec<CscGeneChunk>, ScDataErrors> {
        let n = self.manifest.measurement(RNA).map_err(to_sc)?.n_genes;
        self.read_gene_chunks(indices, &next_block(indices, n))
            .map_err(to_sc)
    }

    fn read_cells_sparse<T>(
        &self,
        indices: &[usize],
        data_layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<T, f32>, ScDataErrors>
    where
        T: BixverseNumeric + FromPrimitive,
    {
        self.read_cells(indices, data_layer).map_err(to_sc)
    }

    fn read_genes_sparse<T>(
        &self,
        indices: &[usize],
        cells_to_keep: Option<&IndexSet<u32>>,
        data_layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<T, f32>, ScDataErrors>
    where
        T: BixverseNumeric + FromPrimitive,
    {
        self.read_genes(indices, cells_to_keep, data_layer)
            .map_err(to_sc)
    }

    fn dims(&self) -> StoreDims {
        StoreDims {
            total_cells: self.manifest.n_cells,
            total_genes: self.manifest.measurement(RNA).map_or(0, |ms| ms.n_genes),
            cell_based: true,
        }
    }

    fn is_cell_based(&self) -> bool {
        true
    }

    fn target_size(&self) -> Option<f32> {
        self.manifest
            .measurement(RNA)
            .ok()
            .map(|ms| ms.target_size)
            .filter(|&t| t != 0.0)
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::ingest_store;
    use crate::ingest::tests::write_source;
    use crate::manifest::OBS_FILE;
    use std::fs;
    use std::path::Path;

    /// Build a source store and an experiment from it.
    ///
    /// ### Params
    ///
    /// * `n_cells` - Cells
    /// * `cps` - Cells per shard
    ///
    /// ### Returns
    ///
    /// The temp dir guard, the source path and the experiment directory.
    fn setup(n_cells: usize, cps: usize) -> (tempfile::TempDir, String, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.bx");
        write_source(&src, n_cells, 13);
        let out = dir.path().join("exp");
        ingest_store(&src.to_string_lossy(), &out, cps, None, None).unwrap();
        (dir, src.to_string_lossy().into_owned(), out)
    }

    /// Assert a remote read equals the same read of the source store.
    ///
    /// ### Params
    ///
    /// * `src` - Source store
    /// * `exp` - Experiment directory
    /// * `cells` - Cells to read
    fn assert_same(src: &str, exp: &Path, cells: &[usize]) {
        let reader = ParallelSparseReader::new(src).unwrap();
        let e = Experiment::open(&exp.to_string_lossy()).unwrap();
        for layer in [DataLayerReturn::Raw, DataLayerReturn::BothLayers] {
            let want = reader.read_cells_sparse::<u32>(cells, &layer).unwrap();
            let got = e.read_cells::<u32>(cells, &layer).unwrap();
            assert_eq!(got.indptr, want.indptr);
            assert_eq!(got.indices, want.indices);
            assert_eq!(got.data, want.data);
            assert_eq!(got.data_2, want.data_2);
            assert_eq!(got.shape, want.shape);
        }
    }

    #[test]
    fn test_remote_round_trip_every_cell() {
        let (_d, src, exp) = setup(47, 10);
        assert_same(&src, &exp, &(0..47).collect::<Vec<_>>());
    }

    #[test]
    fn test_remote_subset_across_shards_unsorted_with_repeats() {
        let (_d, src, exp) = setup(47, 10);
        assert_same(&src, &exp, &[46, 9, 10, 0, 45, 10, 31, 9]);
    }

    #[test]
    fn test_remote_single_shard() {
        let (_d, src, exp) = setup(7, 100);
        assert_same(&src, &exp, &[6, 0, 3]);
        // every row of the one part in order: returned without a copy
        assert_same(&src, &exp, &(0..7).collect::<Vec<_>>());
    }

    #[test]
    fn test_remote_gather_crosses_blocks() {
        let n = 2 * GATHER_BLOCK + 17;
        let (_d, src, exp) = setup(n, 3000);
        let cells: Vec<usize> = (0..n).rev().chain([5, 5]).collect();
        assert_same(&src, &exp, &cells);
    }

    #[test]
    fn test_remote_trait_dims_and_chunks() {
        let (_d, src, exp) = setup(23, 5);
        let e = Experiment::open(&exp.to_string_lossy()).unwrap();
        let reader = ParallelSparseReader::new(&src).unwrap();
        assert_eq!(SingleCellReading::dims(&e), reader.dims());
        let got = e.read_cells_parallel(&[22, 4]).unwrap();
        let want = reader.read_cells_parallel(&[22, 4]).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.indices, w.indices);
            assert_eq!(
                g.data_raw.iter().collect::<Vec<_>>(),
                w.data_raw.iter().collect::<Vec<_>>()
            );
            assert_eq!(g.original_index, w.original_index);
        }

        // gene reads over object_store equal the gene store read locally
        let local =
            ParallelSparseReader::new(&exp.join("ms/rna/genes.bx").to_string_lossy()).unwrap();
        let genes = [12, 0, 5, 5];
        let keep: IndexSet<u32> = [20u32, 3, 7].into_iter().collect();
        for k in [None, Some(&keep)] {
            let got = e
                .read_genes_sparse::<u32>(&genes, k, &DataLayerReturn::BothLayers)
                .unwrap();
            let want = local
                .read_genes_sparse::<u32>(&genes, k, &DataLayerReturn::BothLayers)
                .unwrap();
            assert_eq!((got.indptr, got.indices), (want.indptr, want.indices));
            assert_eq!((got.data, got.data_2), (want.data, want.data_2));
        }
        let err = e.read_genes::<u32>(&[13], None, &DataLayerReturn::Raw);
        assert!(matches!(err, Err(BxAtlasError::InvalidArgument(_))));
    }

    #[test]
    fn test_remote_io_stats_count_every_request() {
        let (_d, _, exp) = setup(12, 5);
        let manifest_len = fs::metadata(exp.join(MANIFEST_FILE)).unwrap().len();
        let e = Experiment::open(&exp.to_string_lossy()).unwrap();
        assert_eq!(
            e.io_stats(),
            IoStats {
                requests: 1,
                bytes: manifest_len
            }
        );
        e.read_cells::<u32>(&[0], &DataLayerReturn::Raw).unwrap();
        let shard = &e.manifest().measurement(RNA).unwrap().shards[0];
        let chunk = e.index(0).chunk_range(0).unwrap();
        assert_eq!(
            e.io_stats(),
            IoStats {
                requests: 4,
                bytes: manifest_len
                    + V5_HEADER_LEN as u64
                    + (shard.size - shard.tail_start)
                    + (chunk.end - chunk.start)
            }
        );
    }

    #[test]
    fn test_remote_out_of_range() {
        let (_d, _, exp) = setup(12, 5);
        let e = Experiment::open(&exp.to_string_lossy()).unwrap();
        let err = e.read_cells::<u32>(&[12], &DataLayerReturn::Raw);
        assert!(matches!(
            err,
            Err(BxAtlasError::CellOutOfRange { cell: 12, .. })
        ));
    }

    #[test]
    fn test_remote_missing_shard() {
        let (_d, _, exp) = setup(12, 5);
        fs::remove_file(exp.join("ms/rna/cells/000001.bx")).unwrap();
        let e = Experiment::open(&exp.to_string_lossy()).unwrap();
        assert!(e.read_cells::<u32>(&[0], &DataLayerReturn::Raw).is_ok());
        let err = e.read_cells::<u32>(&[7], &DataLayerReturn::Raw);
        assert!(matches!(err, Err(BxAtlasError::ObjectStore(_))));
    }

    #[test]
    fn test_remote_read_table_checks_hash() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.bx");
        write_source(&src, 4, 3);
        let out = dir.path().join("exp");
        fs::create_dir_all(&out).unwrap();
        fs::write(out.join(OBS_FILE), b"parquet bytes").unwrap();
        ingest_store(&src.to_string_lossy(), &out, 2, None, None).unwrap();

        let e = Experiment::open(&out.to_string_lossy()).unwrap();
        let obs = e.manifest().obs.clone().unwrap();
        assert_eq!(&e.read_table(&obs).unwrap()[..], b"parquet bytes");

        // same size, one byte flipped
        fs::write(out.join(OBS_FILE), b"parquet bytez").unwrap();
        let err = e.read_table(&obs);
        assert!(matches!(err, Err(BxAtlasError::ObjectMismatch(p)) if p == OBS_FILE));
    }

    #[test]
    fn test_remote_corrupt_chunk() {
        let (_d, _, exp) = setup(12, 5);
        let path = exp.join("ms/rna/cells/000000.bx");
        let mut bytes = fs::read(&path).unwrap();
        // last byte of the first chunk's payload, inside the chunk region
        bytes[V5_HEADER_LEN + 20] ^= 0xff;
        fs::write(&path, bytes).unwrap();
        let e = Experiment::open(&exp.to_string_lossy()).unwrap();
        let err = e.read_cells::<u32>(&[0], &DataLayerReturn::Raw);
        assert!(matches!(err, Err(BxAtlasError::ScData(_))));
    }

    #[test]
    fn test_remote_truncated_tail() {
        let (_d, _, exp) = setup(12, 5);
        let path = exp.join("ms/rna/cells/000000.bx");
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        let e = Experiment::open(&exp.to_string_lossy()).unwrap();
        assert!(e.read_cells::<u32>(&[0], &DataLayerReturn::Raw).is_err());
    }

    #[test]
    fn test_get_ranges_split_matches_slices() {
        let n = 3 * MAX_GET as usize - 7;
        let data: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
        let store = object_store::memory::InMemory::new();
        let path = ObjectPath::from("obj");
        let rt = runtime().unwrap();
        rt.block_on(store.put(&path, data.clone().into())).unwrap();
        let m = MAX_GET;
        let gap = active().unwrap().0.coalesce_gap;
        let ranges = vec![
            // straddles two GETs, out of order, far from the next one
            m - 100..m + 100,
            0..10,
            // overlaps the first, and one past the gap
            m - 50..m + 3000,
            20..30,
            10 + gap + 1..10 + gap + 9,
            // a span cut into three GETs
            5..n as u64,
        ];
        let got = rt
            .block_on(get_ranges_split(
                &store,
                &path,
                &ranges,
                &IoCounters::default(),
            ))
            .unwrap();
        for (r, g) in ranges.iter().zip(&got) {
            assert_eq!(g.as_ref(), &data[r.start as usize..r.end as usize]);
        }
    }
}
