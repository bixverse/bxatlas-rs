//! Atlas-scale, cloud-first storage for single cell counts.
//!
//! An experiment is a directory (local or object storage) holding a
//! `manifest.json`, obs and var as parquet, and the counts as bixverse v5
//! stores: cell-major shards and one gene-major copy. [`manifest`] describes
//! the layout, [`ingest`] writes it, [`remote`] reads one experiment and
//! [`atlas`] many as one.
//!
//! Pre-release: the API and the on-disk layout can still change between
//! versions, so expect to re-ingest.

pub mod atlas;
pub mod errors;
pub mod ingest;
pub mod manifest;
#[cfg(feature = "methods")]
pub mod methods;
#[cfg(feature = "order")]
pub mod order;
pub mod remote;
