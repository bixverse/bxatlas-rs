//! The experiment manifest: the one object a reader fetches to know what
//! exists. Every other object is found through it, never through a bucket
//! listing.
//!
//! Each measurement's counts are shards: plain v5 cell stores of
//! `cells_per_shard` cells (the last one may be shorter), so global cell `i`
//! lives in shard `i / cells_per_shard`. Next to them sit a gene-major copy of
//! all cells in one v5 gene store and `var.parquet`; local gene `j` is row `j`
//! of var, sorted by gene id. The experiment holds one `obs.parquet`.
//!
//! Builds refuse manifests of any version but [`MANIFEST_VERSION`].

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::errors::BxAtlasError;

////////////
// Consts //
////////////

/// Manifest schema version this build reads and writes.
pub const MANIFEST_VERSION: u32 = 1;

/// File name of the manifest inside an experiment.
pub const MANIFEST_FILE: &str = "manifest.json";

/// Cell metadata, relative to the experiment root. Row `i` is cell `i`.
pub const OBS_FILE: &str = "obs.parquet";

/// Gene metadata, relative to a measurement directory. Row `j` is local gene
/// `j`.
pub const VAR_FILE: &str = "var.parquet";

/////////////
// Structs //
/////////////

/// One modality of an experiment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
    /// Features in the measurement.
    pub n_genes: usize,
    /// Cells per shard; every shard but the last holds exactly this many.
    pub cells_per_shard: usize,
    /// Log-CPM target size of the shards, `0.0` when unknown.
    pub target_size: f32,
    /// The cell-major shards, in cell order.
    pub shards: Vec<Shard>,
    /// The gene-major copy of all cells.
    pub genes: GeneStore,
    /// Gene metadata.
    pub var: Table,
}

/// A metadata table (parquet), read whole.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Table {
    /// Object path relative to the experiment root.
    pub path: String,
    /// Size of the object in bytes.
    pub size: u64,
    /// xxh3-64 of the whole object, lower-case hex.
    pub xxh3: String,
}

/// One v5 cell store holding a contiguous run of cells.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Shard {
    /// Object path relative to the experiment root.
    pub path: String,
    /// Cells in the shard.
    pub n_cells: usize,
    /// Size of the object in bytes.
    pub size: u64,
    /// xxh3-64 of the whole object, lower-case hex.
    pub xxh3: String,
    /// Byte offset of the v5 tail (sections and directory). A reader fetches
    /// the header and `tail_start..size` in one request and has the chunk
    /// offsets.
    pub tail_start: u64,
}

/// One v5 gene store holding every cell of a measurement, gene by gene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeneStore {
    /// Object path relative to the experiment root.
    pub path: String,
    /// Size of the object in bytes.
    pub size: u64,
    /// xxh3-64 of the whole object, lower-case hex.
    pub xxh3: String,
    /// Byte offset of the v5 tail, as for [`Shard::tail_start`].
    pub tail_start: u64,
}

//////////////
// Manifest //
//////////////

/// Top level of `manifest.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Schema version, see [`MANIFEST_VERSION`].
    pub format_version: u32,
    /// Cells in the experiment.
    pub n_cells: usize,
    /// One entry per modality, keyed by name (`rna`, `adt`, ...).
    pub measurements: BTreeMap<String, Measurement>,
    /// Cell metadata.
    pub obs: Table,
}

impl Manifest {
    /// Parse and validate a manifest.
    ///
    /// ### Params
    ///
    /// * `bytes` - The JSON
    ///
    /// ### Returns
    ///
    /// The manifest, or [`BxAtlasError::ManifestInvalid`] when a version,
    /// cell count or shard layout does not add up.
    pub fn from_json(bytes: &[u8]) -> Result<Self, BxAtlasError> {
        let bad = |why: String| Err(BxAtlasError::ManifestInvalid(why));
        // the version goes first: another version may not match the schema
        let raw: serde_json::Value = serde_json::from_slice(bytes)?;
        let version = &raw["format_version"];
        if *version != MANIFEST_VERSION {
            return bad(format!(
                "format version {version}, this build reads {MANIFEST_VERSION}"
            ));
        }
        let m: Self = serde_json::from_value(raw)?;
        for (name, ms) in &m.measurements {
            if ms.cells_per_shard == 0 {
                return bad(format!("{name}: zero cells per shard"));
            }
            let n_shards = ms.shards.len();
            let last_ok =
                |i: usize, n: usize| i + 1 == n_shards && (1..=ms.cells_per_shard).contains(&n);
            for (i, s) in ms.shards.iter().enumerate() {
                if s.n_cells != ms.cells_per_shard && !last_ok(i, s.n_cells) {
                    return bad(format!("{name}: shard {i} holds {} cells", s.n_cells));
                }
                if s.tail_start > s.size {
                    return bad(format!("{name}: shard {i} tail past its end"));
                }
            }
            if ms.genes.tail_start > ms.genes.size {
                return bad(format!("{name}: gene store tail past its end"));
            }
            let total: usize = ms.shards.iter().map(|s| s.n_cells).sum();
            if total != m.n_cells {
                return bad(format!(
                    "{name}: shards hold {total} of {} cells",
                    m.n_cells
                ));
            }
        }
        Ok(m)
    }

    /// Serialise to pretty JSON.
    ///
    /// ### Returns
    ///
    /// The bytes.
    pub fn to_json(&self) -> Result<Vec<u8>, BxAtlasError> {
        Ok(serde_json::to_vec_pretty(self)?)
    }

    /// A measurement by name.
    ///
    /// ### Params
    ///
    /// * `name` - Measurement name
    ///
    /// ### Returns
    ///
    /// The measurement, or [`BxAtlasError::ManifestInvalid`] if absent.
    pub fn measurement(&self, name: &str) -> Result<&Measurement, BxAtlasError> {
        self.measurements
            .get(name)
            .ok_or_else(|| BxAtlasError::ManifestInvalid(format!("no measurement '{name}'")))
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-shard manifest at a given version.
    ///
    /// ### Params
    ///
    /// * `version` - `format_version`
    ///
    /// ### Returns
    ///
    /// The JSON.
    fn json(version: u32) -> serde_json::Value {
        let table = |path: &str| serde_json::json!({"path": path, "size": 7, "xxh3": "00"});
        serde_json::json!({
            "format_version": version,
            "n_cells": 3,
            "obs": table(OBS_FILE),
            "measurements": {"rna": {
                "n_genes": 4, "cells_per_shard": 3, "target_size": 0.0,
                "shards": [{"path": "ms/rna/cells/000000.bx", "n_cells": 3,
                            "size": 100, "xxh3": "00", "tail_start": 90}],
                "genes": {"path": "ms/rna/genes.bx", "size": 10, "xxh3": "00",
                          "tail_start": 9},
                "var": table("ms/rna/var.parquet"),
            }},
        })
    }

    #[test]
    fn test_manifest_round_trip() {
        let m = Manifest::from_json(json(MANIFEST_VERSION).to_string().as_bytes()).unwrap();
        assert_eq!(m.obs.path, OBS_FILE);
        assert_eq!(Manifest::from_json(&m.to_json().unwrap()).unwrap(), m);
    }

    #[test]
    fn test_manifest_rejects_other_versions() {
        for v in [0, 2, 3] {
            let mut m = json(v);
            m.as_object_mut().unwrap().remove("obs");
            let err = Manifest::from_json(m.to_string().as_bytes());
            assert!(matches!(err, Err(BxAtlasError::ManifestInvalid(_))), "{v}");
        }
    }

    #[test]
    fn test_manifest_rejects_missing_tables_and_gene_store() {
        let mut no_obs = json(MANIFEST_VERSION);
        no_obs.as_object_mut().unwrap().remove("obs");
        let without = |key: &str| {
            let mut m = json(MANIFEST_VERSION);
            let rna = m["measurements"]["rna"].as_object_mut().unwrap();
            rna.remove(key).unwrap();
            m
        };
        for m in [no_obs, without("genes"), without("var")] {
            let err = Manifest::from_json(m.to_string().as_bytes());
            assert!(matches!(err, Err(BxAtlasError::ManifestJson(_))), "{m}");
        }
    }

    #[test]
    fn test_manifest_rejects_bad_gene_tail() {
        let mut m = json(MANIFEST_VERSION);
        m["measurements"]["rna"]["genes"]["tail_start"] = 11.into();
        let err = Manifest::from_json(m.to_string().as_bytes());
        assert!(matches!(err, Err(BxAtlasError::ManifestInvalid(_))));
    }
}
