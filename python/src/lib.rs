//! Python bindings behind `bxatlas`.

use bixverse_sc::mc_generation::cell_aggregation_utils::{
    get_pseudo_bulked_counts_sparse, parse_pseudo_bulk,
};
use bixverse_sc::sc_analysis::dge_pathway_scores::parse_auc_type;
use bixverse_sc_data::errors::ScDataErrors;
use bixverse_sc_data::h5::h5ad::parse_raw_slot;
use bixverse_sc_data::h5::h5ad_frame::{ColumnData, read_h5ad_frame as read_frame};
use bixverse_sc_data::prelude::{DataLayerReturn, ParallelSparseReader, SingleCellReading};
use bxatlas::errors::BxAtlasError;
use bxatlas::ingest::RNA;
use bxatlas::{atlas, methods, remote};
use indexmap::IndexSet;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::path::PathBuf;

///////////
// Types //
///////////

/// Compressed sparse parts handed to Python: data, indices, indptr and
/// shape.
type SparseParts<'py> = (
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u64>>,
    (usize, usize),
);

/// Pseudobulk CSR parts handed to Python: data, indices, indptr and shape.
type BulkParts<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u64>>,
    (usize, usize),
);

/// VST statistics of one experiment: position, mean, variance, expected
/// variance and standardised variance.
type HvgParts<'py> = (
    usize,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Columns of an h5ad dataframe (`obs` or `var`), decoded by bixverse.
type FrameParts<'py> = (
    Option<Bound<'py, PyAny>>,
    Vec<(String, Bound<'py, PyAny>)>,
    Vec<String>,
);

/////////////
// Helpers //
/////////////

/// Raise a bxatlas error in Python.
///
/// ### Params
///
/// * `e` - The error
///
/// ### Returns
///
/// `ValueError` for bad arguments and indices and for a store in an older or
/// newer format, `RuntimeError` otherwise.
fn to_py(e: BxAtlasError) -> PyErr {
    match e {
        BxAtlasError::InvalidArgument(_) | BxAtlasError::CellOutOfRange { .. } => {
            PyValueError::new_err(e.to_string())
        }
        BxAtlasError::ScData(ScDataErrors::FileVersionMismatch { expected, found }) => {
            PyValueError::new_err(format!(
                "store is format v{found}, this build reads v{expected}: \
                 upgrade or regenerate it in bixverse"
            ))
        }
        e => PyRuntimeError::new_err(e.to_string()),
    }
}

/// Indices from Python as `usize`.
///
/// ### Params
///
/// * `idx` - The indices
/// * `what` - What they index, for the error
///
/// ### Returns
///
/// The indices, or `ValueError` for a negative one.
fn to_usize(idx: &PyReadonlyArray1<'_, i64>, what: &str) -> PyResult<Vec<usize>> {
    idx.as_array()
        .iter()
        .map(|&i| usize::try_from(i))
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err(format!("{what} indices must be non-negative")))
}

////////////////
// Experiment //
////////////////

/// An experiment opened for reading.
#[pyclass(frozen, module = "bxatlas._bxatlas")]
struct Experiment {
    /// The Rust reader.
    inner: remote::Experiment,
}

#[pymethods]
impl Experiment {
    /// Open an experiment by URL: fetches the manifest only.
    ///
    /// ### Params
    ///
    /// * `url` - `s3://bucket/prefix` or a local directory
    ///
    /// ### Returns
    ///
    /// The experiment.
    #[new]
    fn new(py: Python<'_>, url: &str) -> PyResult<Self> {
        let inner = py.detach(|| remote::Experiment::open(url)).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Cells in the experiment.
    #[getter]
    fn n_cells(&self) -> usize {
        self.inner.manifest().n_cells
    }

    /// Genes in the `rna` measurement.
    #[getter]
    fn n_genes(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .manifest()
            .measurement(RNA)
            .map_err(to_py)?
            .n_genes)
    }

    /// The manifest as JSON.
    ///
    /// ### Returns
    ///
    /// The JSON string.
    fn manifest_json(&self) -> PyResult<String> {
        let bytes = self.inner.manifest().to_json().map_err(to_py)?;
        Ok(String::from_utf8(bytes).expect("serde_json writes UTF-8"))
    }

    /// Fetch a metadata table, checked against its size and xxh3.
    ///
    /// ### Params
    ///
    /// * `name` - `"obs"` or `"var"` (of the `rna` measurement)
    ///
    /// ### Returns
    ///
    /// The parquet bytes, `ValueError` when the manifest lists no such table,
    /// `RuntimeError` when the object does not match its entry.
    fn read_table<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyBytes>> {
        let m = self.inner.manifest();
        let table = match name {
            "obs" => m.obs.as_ref(),
            "var" => m.measurement(RNA).map_err(to_py)?.var.as_ref(),
            _ => return Err(PyValueError::new_err(format!("unknown table '{name}'"))),
        }
        .ok_or_else(|| PyValueError::new_err(format!("no {name} table, re-ingest it")))?;
        let bytes = py.detach(|| self.inner.read_table(table)).map_err(to_py)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Requests made and bytes received since the experiment was opened.
    ///
    /// ### Returns
    ///
    /// `(requests, bytes)`, the manifest fetch included.
    fn io_stats(&self) -> (u64, u64) {
        let s = self.inner.io_stats();
        (s.requests, s.bytes)
    }

    /// Read raw counts of cells as CSR parts.
    ///
    /// ### Params
    ///
    /// * `cells` - Cell indices, in output row order
    ///
    /// ### Returns
    ///
    /// `(data, indices, indptr, shape)`.
    fn read_cells<'py>(
        &self,
        py: Python<'py>,
        cells: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<SparseParts<'py>> {
        let cells = to_usize(&cells, "cell")?;
        let csr = py
            .detach(|| self.inner.read_cells::<u32>(&cells, &DataLayerReturn::Raw))
            .map_err(to_py)?;
        Ok((
            csr.data.into_pyarray(py),
            csr.indices.into_pyarray(py),
            csr.indptr.into_pyarray(py),
            csr.shape,
        ))
    }
}

///////////
// Atlas //
///////////

/// Several experiments read as one, over the union gene space.
#[pyclass(frozen, module = "bxatlas._bxatlas")]
struct Atlas {
    /// The Rust atlas.
    inner: atlas::Atlas,
}

#[pymethods]
impl Atlas {
    /// Build an atlas; opens nothing.
    ///
    /// ### Params
    ///
    /// * `urls` - Experiment roots, in dense cell index order
    /// * `n_cells` - Cells per experiment
    /// * `gene_maps` - Universe gene id of every local gene, per experiment
    /// * `n_genes` - Genes in the universe
    /// * `target_size` - Log-CPM target of every experiment
    ///
    /// ### Returns
    ///
    /// The atlas.
    #[new]
    fn new(
        urls: Vec<String>,
        n_cells: Vec<usize>,
        gene_maps: Vec<PyReadonlyArray1<'_, u32>>,
        n_genes: usize,
        target_size: f32,
    ) -> PyResult<Self> {
        let experiments = urls
            .into_iter()
            .zip(n_cells)
            .zip(gene_maps)
            .map(|((url, n_cells), map)| atlas::ExperimentRef {
                url,
                n_cells,
                gene_map: map.as_array().to_vec(),
            })
            .collect();
        let inner = atlas::Atlas::new(experiments, n_genes, target_size).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Read raw counts of cells over the universe genes as CSR parts.
    ///
    /// ### Params
    ///
    /// * `cells` - Dense cell indices, in output row order
    ///
    /// ### Returns
    ///
    /// `(data, indices, indptr, shape)`.
    fn read_cells<'py>(
        &self,
        py: Python<'py>,
        cells: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<SparseParts<'py>> {
        let cells = to_usize(&cells, "cell")?;
        let csr = py
            .detach(|| self.inner.read_cells::<u32>(&cells, &DataLayerReturn::Raw))
            .map_err(to_py)?;
        Ok((
            csr.data.into_pyarray(py),
            csr.indices.into_pyarray(py),
            csr.indptr.into_pyarray(py),
            csr.shape,
        ))
    }

    /// Read raw counts of universe genes as CSC parts.
    ///
    /// ### Params
    ///
    /// * `genes` - Universe gene ids, in output column order
    /// * `cells` - Distinct dense cell indices in output row order, or `None`
    ///   for all cells
    ///
    /// ### Returns
    ///
    /// `(data, indices, indptr, shape)`.
    fn read_genes<'py>(
        &self,
        py: Python<'py>,
        genes: PyReadonlyArray1<'py, i64>,
        cells: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<SparseParts<'py>> {
        let genes = to_usize(&genes, "gene")?;
        let keep = match cells {
            Some(cells) => {
                let cells = to_usize(&cells, "cell")?;
                let keep: IndexSet<u32> = cells
                    .iter()
                    .map(|&c| u32::try_from(c))
                    .collect::<Result<_, _>>()
                    .map_err(|_| PyValueError::new_err("cell index past u32"))?;
                if keep.len() != cells.len() {
                    return Err(PyValueError::new_err("cell indices must be distinct"));
                }
                Some(keep)
            }
            None => None,
        };
        let csc = py
            .detach(|| {
                self.inner
                    .read_genes::<u32>(&genes, keep.as_ref(), &DataLayerReturn::Raw)
            })
            .map_err(to_py)?;
        Ok((
            csc.data.into_pyarray(py),
            csc.indices.into_pyarray(py),
            csc.indptr.into_pyarray(py),
            csc.shape,
        ))
    }

    /// Write cells into a local bixverse store, see `atlas::materialise`.
    ///
    /// ### Params
    ///
    /// * `cells` - Dense cell indices; store cell `i` is `cells[i]`
    /// * `out_dir` - Store directory
    /// * `gene_file_mem_bytes` - Phase buffer budget of the gene file build
    ///
    /// ### Returns
    ///
    /// The universe gene id of every store gene.
    fn materialise<'py>(
        &self,
        py: Python<'py>,
        cells: PyReadonlyArray1<'py, i64>,
        out_dir: PathBuf,
        gene_file_mem_bytes: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let cells = to_usize(&cells, "cell")?;
        let genes = py
            .detach(|| atlas::materialise(&self.inner, &cells, &out_dir, gene_file_mem_bytes))
            .map_err(to_py)?;
        Ok(genes.into_pyarray(py))
    }

    /// Requests made and bytes received by the atlas readers so far.
    ///
    /// ### Returns
    ///
    /// `(requests, bytes)` per experiment, in atlas order.
    fn io_stats(&self) -> Vec<(u64, u64)> {
        self.inner
            .io_stats()
            .into_iter()
            .map(|s| (s.requests, s.bytes))
            .collect()
    }

    /// Mann-Whitney DGE between two groups, see `methods::mann_whitney`.
    ///
    /// ### Params
    ///
    /// * `grp_1` - Dense cell indices of group 1
    /// * `grp_2` - Dense cell indices of group 2
    /// * `min_proportion` - Minimum proportion of expressing cells in either
    ///   group
    /// * `alternative` - `"twosided"`, `"greater"` or `"less"`
    ///
    /// ### Returns
    ///
    /// Dict with `lfc`, `auroc`, `prop1`, `prop2`, `z_scores`, `p_values` and
    /// `fdr` over the kept genes and the universe-long `genes_to_keep`.
    fn mann_whitney<'py>(
        &self,
        py: Python<'py>,
        grp_1: PyReadonlyArray1<'py, i64>,
        grp_2: PyReadonlyArray1<'py, i64>,
        min_proportion: f32,
        alternative: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let g1 = to_usize(&grp_1, "cell")?;
        let g2 = to_usize(&grp_2, "cell")?;
        let res = py
            .detach(|| methods::mann_whitney(&self.inner, &g1, &g2, min_proportion, alternative))
            .map_err(to_py)?;
        let out = PyDict::new(py);
        out.set_item("lfc", res.lfc.into_pyarray(py))?;
        out.set_item("auroc", res.auroc.into_pyarray(py))?;
        out.set_item("prop1", res.prop1.into_pyarray(py))?;
        out.set_item("prop2", res.prop2.into_pyarray(py))?;
        out.set_item("z_scores", res.z_scores.into_pyarray(py))?;
        out.set_item("p_values", res.p_vals.into_pyarray(py))?;
        out.set_item("fdr", res.fdr.into_pyarray(py))?;
        out.set_item("genes_to_keep", res.genes_to_keep.into_pyarray(py))?;
        Ok(out)
    }

    /// AUCell scores, see `methods::aucell`.
    ///
    /// ### Params
    ///
    /// * `gene_sets` - Universe gene ids per set
    /// * `cells` - Dense cell indices, in output order
    /// * `auc_type` - `"recovery"`, `"mannwhitney"` or `"ap"`
    /// * `max_rank` - Rank cutoff for the recovery AUC, `None` to auto-pick
    ///
    /// ### Returns
    ///
    /// Scores, sets x cells, flattened row-major.
    fn aucell<'py>(
        &self,
        py: Python<'py>,
        gene_sets: Vec<PyReadonlyArray1<'py, i64>>,
        cells: PyReadonlyArray1<'py, i64>,
        auc_type: &str,
        max_rank: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let sets = gene_sets
            .iter()
            .map(|s| to_usize(s, "gene"))
            .collect::<PyResult<Vec<_>>>()?;
        let cells = to_usize(&cells, "cell")?;
        let kind = parse_auc_type(auc_type)
            .ok_or_else(|| PyValueError::new_err(format!("unknown auc_type '{auc_type}'")))?;
        let scores = py
            .detach(|| methods::aucell(&self.inner, &sets, &cells, kind, max_rank))
            .map_err(to_py)?;
        Ok(scores.concat().into_pyarray(py))
    }

    /// VST HVG statistics per experiment, see `methods::hvg`.
    ///
    /// ### Params
    ///
    /// * `cells` - Dense cell indices, distinct
    /// * `loess_span` - Span of the loess fit
    /// * `clip_max` - Clip of the standardised values, `None` for the square
    ///   root of the cell count
    ///
    /// ### Returns
    ///
    /// One `(experiment, mean, var, var_exp, var_std)` per experiment holding
    /// any of the cells, over its local genes.
    fn hvg<'py>(
        &self,
        py: Python<'py>,
        cells: PyReadonlyArray1<'py, i64>,
        loess_span: f32,
        clip_max: Option<f32>,
    ) -> PyResult<Vec<HvgParts<'py>>> {
        let cells = to_usize(&cells, "cell")?;
        let res = py
            .detach(|| methods::hvg(&self.inner, &cells, loess_span, clip_max))
            .map_err(to_py)?;
        Ok(res
            .into_iter()
            .map(|(e, r)| {
                (
                    e,
                    r.mean.into_pyarray(py),
                    r.var.into_pyarray(py),
                    r.var_exp.into_pyarray(py),
                    r.var_std.into_pyarray(py),
                )
            })
            .collect())
    }

    /// Pseudobulk groups of cells over the universe genes.
    ///
    /// ### Params
    ///
    /// * `groups` - Dense cell indices per group
    /// * `kind` - `"raw"` sums the counts, `"norm"` averages the log-CPM
    ///
    /// ### Returns
    ///
    /// CSR parts `(data, indices, indptr, shape)`, groups x universe genes.
    fn pseudobulk<'py>(
        &self,
        py: Python<'py>,
        groups: Vec<PyReadonlyArray1<'py, i64>>,
        kind: &str,
    ) -> PyResult<BulkParts<'py>> {
        let groups = groups
            .iter()
            .map(|g| to_usize(g, "cell"))
            .collect::<PyResult<Vec<_>>>()?;
        let n_cells = self.inner.n_cells();
        if let Some(&cell) = groups.iter().flatten().find(|&&c| c >= n_cells) {
            return Err(to_py(BxAtlasError::CellOutOfRange { cell, n_cells }));
        }
        let kind = parse_pseudo_bulk(kind)
            .ok_or_else(|| PyValueError::new_err(format!("unknown pseudobulk kind '{kind}'")))?;
        let csr = py
            .detach(|| get_pseudo_bulked_counts_sparse(&self.inner, &groups, kind, 0))
            .map_err(|e| to_py(e.into()))?;
        Ok((
            csr.data.into_pyarray(py),
            csr.indices.into_pyarray(py),
            csr.indptr.into_pyarray(py),
            csr.shape,
        ))
    }
}

/////////////
// Helpers //
/////////////

/// A decoded h5ad column as `(kind, values)`: `"int"`, `"float"`, `"bool"`
/// and `"str"` carry a list with `None` for missing, `"cat"` carries
/// `(codes, categories)`.
///
/// ### Params
///
/// * `py` - The interpreter
/// * `col` - The column
///
/// ### Returns
///
/// The tuple.
fn column_to_py(py: Python<'_>, col: ColumnData) -> PyResult<Bound<'_, PyAny>> {
    let t = match col {
        ColumnData::Integer(v) => ("int", v).into_pyobject(py)?.into_any(),
        ColumnData::Double(v) => ("float", v).into_pyobject(py)?.into_any(),
        ColumnData::Boolean(v) => ("bool", v).into_pyobject(py)?.into_any(),
        ColumnData::String(v) => ("str", v).into_pyobject(py)?.into_any(),
        ColumnData::Categorical { codes, categories } => {
            ("cat", (codes.into_pyarray(py), categories))
                .into_pyobject(py)?
                .into_any()
        }
    };
    Ok(t)
}

////////////
// Python //
////////////

/// Write the raw counts of an h5ad file as a local v5 cell store.
///
/// ### Params
///
/// * `h5ad` - The h5ad file
/// * `dst` - Store to write
/// * `raw_slot` - `"X"`, `"raw"` or `"layers.counts"`
#[pyfunction]
fn h5ad_to_store(py: Python<'_>, h5ad: PathBuf, dst: PathBuf, raw_slot: &str) -> PyResult<()> {
    let slot = parse_raw_slot(raw_slot)
        .ok_or_else(|| PyValueError::new_err(format!("unknown raw slot '{raw_slot}'")))?;
    py.detach(|| bxatlas::ingest::h5ad_to_store(&h5ad, &dst, slot))
        .map_err(to_py)
}

/// Order the cells of a local v5 store by expression.
///
/// ### Params
///
/// * `src` - The store
/// * `n_clusters` - k-means centroids, `None` for 32 (at most `n_cells`)
/// * `seed` - Seed for the PCA and k-means
///
/// ### Returns
///
/// Source cell of every output cell.
#[pyfunction]
fn auto_cell_order<'py>(
    py: Python<'py>,
    src: PathBuf,
    n_clusters: Option<usize>,
    seed: usize,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    let order = py
        .detach(|| bxatlas::order::auto_cell_order(&src.to_string_lossy(), n_clusters, seed))
        .map_err(to_py)?;
    Ok(order.into_pyarray(py))
}

/// Ingest a local v5 cell store into an experiment directory.
///
/// ### Params
///
/// * `src` - The store
/// * `out_dir` - Experiment directory
/// * `cells_per_shard` - Cells per shard
/// * `cell_order` - Source cell of every experiment cell, distinct; cells left
///   out are dropped. `None` keeps every cell in source order
/// * `gene_order` - Source gene of every experiment gene, or `None` for the
///   source order
///
/// ### Returns
///
/// The manifest as JSON.
#[pyfunction]
fn ingest_store(
    py: Python<'_>,
    src: PathBuf,
    out_dir: PathBuf,
    cells_per_shard: usize,
    cell_order: Option<PyReadonlyArray1<'_, i64>>,
    gene_order: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<String> {
    let cells = cell_order.map(|o| to_usize(&o, "cell")).transpose()?;
    let genes = gene_order.map(|o| to_usize(&o, "gene")).transpose()?;
    let m = py
        .detach(|| {
            bxatlas::ingest::ingest_store(
                &src.to_string_lossy(),
                &out_dir,
                cells_per_shard,
                cells.as_deref(),
                genes.as_deref(),
            )
        })
        .map_err(to_py)?;
    Ok(String::from_utf8(m.to_json().map_err(to_py)?).expect("serde_json writes UTF-8"))
}

/// Cells and genes of a local v5 store, from its header.
///
/// ### Params
///
/// * `src` - The store
///
/// ### Returns
///
/// `(n_cells, n_genes)`.
#[pyfunction]
fn store_dims(src: PathBuf) -> PyResult<(usize, usize)> {
    let dims = ParallelSparseReader::new(&src.to_string_lossy())
        .map_err(|e| to_py(e.into()))?
        .dims();
    Ok((dims.total_cells, dims.total_genes))
}

/// Set how reads talk to object storage for the whole process, see
/// `remote::ReadSettings`.
///
/// ### Params
///
/// * `preset` - `"remote"` or `"in_region"`
/// * `max_requests` - Overrides the preset's GETs in flight
/// * `coalesce_gap` - Overrides the preset's gap in bytes
#[pyfunction]
#[pyo3(signature = (preset, max_requests=None, coalesce_gap=None))]
fn set_read_settings(
    preset: &str,
    max_requests: Option<usize>,
    coalesce_gap: Option<u64>,
) -> PyResult<()> {
    let mut s = remote::ReadSettings::preset(preset).map_err(to_py)?;
    s.max_requests = max_requests.unwrap_or(s.max_requests);
    s.coalesce_gap = coalesce_gap.unwrap_or(s.coalesce_gap);
    remote::set_read_settings(s).map_err(to_py)
}

/// Read an h5ad dataframe group.
///
/// ### Params
///
/// * `h5ad` - The h5ad file
/// * `group` - `"obs"` or `"var"`
///
/// ### Returns
///
/// `(index, columns, skipped)`: the index column or `None`, every decoded
/// column by name (see `column_to_py`), and the names left out for an
/// unsupported encoding.
#[pyfunction]
fn read_h5ad_frame<'py>(py: Python<'py>, h5ad: PathBuf, group: &str) -> PyResult<FrameParts<'py>> {
    let frame = py
        .detach(|| read_frame(&h5ad, group))
        .map_err(|e| to_py(e.into()))?;
    let idx = frame.idx.map(|c| column_to_py(py, c)).transpose()?;
    let cols = frame
        .cols
        .into_iter()
        .map(|(name, c)| Ok((name, column_to_py(py, c)?)))
        .collect::<PyResult<_>>()?;
    Ok((idx, cols, frame.skipped))
}

/// The `_bxatlas` extension module.
#[pymodule]
fn _bxatlas(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Experiment>()?;
    m.add_class::<Atlas>()?;
    m.add_function(wrap_pyfunction!(auto_cell_order, m)?)?;
    m.add_function(wrap_pyfunction!(h5ad_to_store, m)?)?;
    m.add_function(wrap_pyfunction!(ingest_store, m)?)?;
    m.add_function(wrap_pyfunction!(read_h5ad_frame, m)?)?;
    m.add_function(wrap_pyfunction!(set_read_settings, m)?)?;
    m.add_function(wrap_pyfunction!(store_dims, m)?)?;
    Ok(())
}
