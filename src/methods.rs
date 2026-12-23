//! One-pass analyses on an atlas: the bixverse-sc methods run against the
//! remote readers.
//!
//! Each function decides the reader and the gene space; the numerics are
//! upstream. Experiments measure different genes, so a gene an experiment did
//! not measure must never pass for a zero: DGE keeps only genes every
//! contributing experiment measured, AUCell and HVG run on each experiment's
//! own genes.

use bixverse_core::core::math::stats::p_adjust_fdr;
use bixverse_sc::sc_analysis::dge_pathway_scores::{
    AucType, AucellParams, DgeMannWhitneyRes, calculate_aucell_streaming,
    calculate_dge_grps_mann_whitney,
};
use bixverse_sc::sc_processing::hvg::{HvgRes, get_hvg_vst_streaming};

use crate::atlas::Atlas;
use crate::errors::BxAtlasError;

/////////////
// Helpers //
/////////////

/// Universe genes measured by every experiment that holds one of the cells.
///
/// ### Params
///
/// * `atlas` - The atlas
/// * `cells` - Dense cell indices
///
/// ### Returns
///
/// Mask over the universe genes, or [`BxAtlasError::CellOutOfRange`].
fn measured_by_all(atlas: &Atlas, cells: &[usize]) -> Result<Vec<bool>, BxAtlasError> {
    let (locals, _) = atlas.split_cells(cells)?;
    let touched: Vec<usize> = (0..atlas.n_experiments())
        .filter(|&e| !locals[e].is_empty())
        .collect();
    let mut count = vec![0usize; atlas.n_genes()];
    for &e in &touched {
        for &g in atlas.gene_map(e) {
            count[g as usize] += 1;
        }
    }
    Ok(count.into_iter().map(|c| c == touched.len()).collect())
}

/////////
// DGE //
/////////

/// Mann-Whitney DGE between two groups of atlas cells.
///
/// Runs over the union genes, then keeps only genes measured by every
/// experiment behind either group: elsewhere a group's zeros would be
/// "not measured". The FDR is recomputed over the genes kept.
///
/// ### Params
///
/// * `atlas` - The atlas
/// * `grp_1` - Dense cell indices of group 1
/// * `grp_2` - Dense cell indices of group 2
/// * `min_proportion` - Proportion of cells expressing a gene in at least one
///   group for the gene to be tested
/// * `alternative` - `"twosided"`, `"greater"` or `"less"`
///
/// ### Returns
///
/// The upstream result over the kept genes; `genes_to_keep` is the mask over
/// the universe. [`BxAtlasError::InvalidArgument`] for an empty group.
pub fn mann_whitney(
    atlas: &Atlas,
    grp_1: &[usize],
    grp_2: &[usize],
    min_proportion: f32,
    alternative: &str,
) -> Result<DgeMannWhitneyRes, BxAtlasError> {
    if grp_1.is_empty() || grp_2.is_empty() {
        return Err(BxAtlasError::InvalidArgument(
            "both groups need at least one cell".into(),
        ));
    }
    let both: Vec<usize> = grp_1.iter().chain(grp_2).copied().collect();
    let measured = measured_by_all(atlas, &both)?;
    let res =
        calculate_dge_grps_mann_whitney(atlas, grp_1, grp_2, min_proportion, alternative, true, 0)?;

    // positions within the upstream (kept) vectors that survive the mask
    let kept: Vec<usize> = (0..res.genes_to_keep.len())
        .filter(|&g| res.genes_to_keep[g])
        .collect();
    let pos: Vec<usize> = kept
        .iter()
        .enumerate()
        .filter(|&(_, &g)| measured[g])
        .map(|(i, _)| i)
        .collect();
    let pick_f32 = |v: &[f32]| pos.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let pick_f64 = |v: &[f64]| pos.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let p_vals = pick_f64(&res.p_vals);
    Ok(DgeMannWhitneyRes {
        lfc: pick_f32(&res.lfc),
        auroc: pick_f32(&res.auroc),
        mean1: pick_f64(&res.mean1),
        mean2: pick_f64(&res.mean2),
        prop1: pick_f32(&res.prop1),
        prop2: pick_f32(&res.prop2),
        z_scores: pick_f64(&res.z_scores),
        fdr: p_adjust_fdr(&p_vals),
        p_vals,
        genes_to_keep: res
            .genes_to_keep
            .iter()
            .zip(&measured)
            .map(|(&k, &m)| k && m)
            .collect(),
    })
}

////////////
// AUCell //
////////////

/// AUCell scores of atlas cells, each experiment on its own genes.
///
/// A cell is ranked among the genes its experiment measured, and each gene
/// set is cut down to the genes that experiment measured. Ranking over the
/// union would put unmeasured genes at the bottom of every cell and shift the
/// recovery curve with the panel. Standardisation is left to the caller,
/// since upstream would z-score per experiment.
///
/// ### Params
///
/// * `atlas` - The atlas
/// * `gene_sets` - Universe gene ids per set
/// * `cells` - Dense cell indices, in output order
/// * `auc_type` - Which statistic
/// * `max_rank` - Rank cutoff for [`AucType::Recovery`], `None` for 5 % of
///   each experiment's genes
///
/// ### Returns
///
/// Scores as sets x cells. A set with no gene in an experiment scores `NaN`
/// for that experiment's cells.
pub fn aucell(
    atlas: &Atlas,
    gene_sets: &[Vec<usize>],
    cells: &[usize],
    auc_type: AucType,
    max_rank: Option<usize>,
) -> Result<Vec<Vec<f32>>, BxAtlasError> {
    let (locals, targets) = atlas.split_cells(cells)?;
    let mut out = vec![vec![f32::NAN; cells.len()]; gene_sets.len()];
    for e in (0..atlas.n_experiments()).filter(|&e| !locals[e].is_empty()) {
        let (sets, local_sets): (Vec<usize>, Vec<Vec<usize>>) = gene_sets
            .iter()
            .enumerate()
            .map(|(s, set)| (s, atlas.local_genes(e, set).1))
            .filter(|(_, local)| !local.is_empty())
            .unzip();
        if sets.is_empty() {
            continue;
        }
        let params = AucellParams {
            auc_type,
            max_rank,
            standardise: false,
            ..Default::default()
        };
        let scores = calculate_aucell_streaming(
            atlas.experiment(e)?,
            &local_sets,
            &locals[e],
            Some(params),
            0,
        )?;
        for (&s, row) in sets.iter().zip(scores) {
            for (&t, v) in targets[e].iter().zip(row) {
                out[s][t] = v;
            }
        }
    }
    Ok(out)
}

/////////
// HVG //
/////////

/// VST highly variable gene statistics per experiment, on its own genes.
///
/// Reads each experiment's gene-major copy in gene batches; the cell
/// selection filters the accumulation, so every byte of `genes.bx` is read
/// whatever the selection.
///
/// ### Params
///
/// * `atlas` - The atlas
/// * `cells` - Dense cell indices, distinct
/// * `loess_span` - Span of the mean-variance loess fit
/// * `clip_max` - Clip of the standardised values, `None` for the square root
///   of the experiment's selected cell count
///
/// ### Returns
///
/// `(experiment position, statistics over its local genes)` for every
/// experiment holding at least one of the cells, in atlas order.
pub fn hvg(
    atlas: &Atlas,
    cells: &[usize],
    loess_span: f32,
    clip_max: Option<f32>,
) -> Result<Vec<(usize, HvgRes)>, BxAtlasError> {
    let (locals, _) = atlas.split_cells(cells)?;
    (0..atlas.n_experiments())
        .filter(|&e| !locals[e].is_empty())
        .map(|e| {
            let res =
                get_hvg_vst_streaming(atlas.experiment(e)?, &locals[e], loess_span, clip_max, 0)?;
            Ok((e, res))
        })
        .collect()
}
