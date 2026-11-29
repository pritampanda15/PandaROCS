//! Multi-threaded `rayon` virtual screening engine supporting:
//! - Single-query and multi-query consensus screening (`Max`, `Mean`, `ReciprocalRank`)
//! - Optional receptor pocket exclusion volumes
//! - Exact Cauchy-Schwarz zero-false-negative prefiltering
//! - Bounded top-K hit collection and best-conformer-per-molecule deduplication

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::exclusion::CanonicalExclusion;
use crate::gaussian::{cauchy_schwarz_max_tanimoto, compute_color_self_overlap, ConformerRep};
use crate::math::RigidTransform;
use crate::molecule::ColorForceField;
use crate::optimizer::{
    align_conformers_with_exclusion, AlignConfig, AlignScratch, ScoreMetric, SimilarityScores,
};
use crate::store::ProdbStore;

/// Multi-query consensus fusion strategy when screening with >1 query conformers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsensusMode {
    /// Take the highest score achieved against any query conformer (ROCS default).
    Max,
    /// Take the arithmetic mean score across all query conformers.
    Mean,
    /// Reciprocal Rank Fusion (`sum 1 / (60 + rank_q)`), robust across heterogeneous query sizes.
    ReciprocalRank,
}

/// Screening options controlling filtering, deduplication, consensus fusion, and ranking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenConfig {
    pub align: AlignConfig,
    /// Maximum number of top-ranked hits to return.
    pub top_k: usize,
    /// Minimum rank metric score required to retain a hit (enables exact Cauchy-Schwarz skipping!).
    pub min_score: f32,
    /// If true, keep only the highest-scoring conformer per base molecule (`mol_id`).
    pub best_per_mol: bool,
    /// If true, apply the mathematically exact Cauchy-Schwarz upper bound to skip conformers
    /// that cannot mathematically reach `min_score`.
    pub use_cauchy_schwarz_prefilter: bool,
    /// Consensus fusion strategy for multi-query screening.
    pub consensus: ConsensusMode,
}

impl Default for ScreenConfig {
    fn default() -> Self {
        Self {
            align: AlignConfig::default(),
            top_k: 100,
            min_score: 0.0,
            best_per_mol: true,
            use_cauchy_schwarz_prefilter: true,
            consensus: ConsensusMode::Max,
        }
    }
}

/// A single ranked virtual screening hit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenHit {
    pub rank: usize,
    pub conf_index: usize,
    pub conf_name: String,
    pub mol_name: String,
    pub mol_id: u32,
    pub query_name: String,
    pub best_query_index: usize,
    pub rank_score: f32,
    pub scores: SimilarityScores,
    /// Rigid transform mapping original conformer coordinates into the winning query's original frame.
    pub transform: RigidTransform,
}

/// Telemetry returned alongside screening hits.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenReport {
    pub hits: Vec<ScreenHit>,
    pub total_conformers: u64,
    pub conformers_evaluated: u64,
    pub conformers_pruned: u64,
    pub elapsed_secs: f64,
    pub conformers_per_sec: f64,
}

/// Screens a single query `ConformerRep` against a memory-mapped `ProdbStore` in parallel.
pub fn screen_prodb(
    query: &ConformerRep,
    store: &ProdbStore,
    config: &ScreenConfig,
) -> ScreenReport {
    screen_prodb_multi(std::slice::from_ref(query), None, store, config)
}

/// Screens one or more query `ConformerRep`s (with optional per-query receptor exclusion volumes)
/// against a memory-mapped `ProdbStore` in parallel across all CPU cores.
pub fn screen_prodb_multi(
    queries: &[ConformerRep],
    exclusions: Option<&[Option<CanonicalExclusion>]>,
    store: &ProdbStore,
    config: &ScreenConfig,
) -> ScreenReport {
    let t0 = Instant::now();
    if queries.is_empty() || store.is_empty() {
        return empty_report(store.len() as u64, t0.elapsed().as_secs_f64());
    }

    let n = store.len();
    let records = store.records();
    let q_views: Vec<_> = queries.iter().map(|q| q.view()).collect();
    let pruned_counter = AtomicU64::new(0);
    let evaluated_counter = AtomicU64::new(0);

    let custom_color_weights =
        config.align.scoring.color_ff.weights != ColorForceField::implicit_mills_dean().weights;

    // Parallel evaluation over mmap'd records
    let all_candidates: Vec<CandidateEval> = (0..n)
        .into_par_iter()
        .fold(
            || (AlignScratch::default(), Vec::<CandidateEval>::new()),
            |(mut scratch, mut local), idx| {
                let rec = &records[idx];
                let mut fit_view = store.conformer_view(idx);
                if custom_color_weights && fit_view.num_colors > 0 {
                    fit_view.self_color_overlap = compute_color_self_overlap(
                        fit_view.color_x,
                        fit_view.color_y,
                        fit_view.color_z,
                        fit_view.color_alpha,
                        fit_view.color_weight,
                        fit_view.color_type,
                        &config.align.scoring.color_ff,
                    );
                }

                if should_prune_multi(
                    &q_views,
                    rec.self_shape_overlap,
                    fit_view.self_color_overlap,
                    config,
                ) {
                    pruned_counter.fetch_add(1, Ordering::Relaxed);
                    return (scratch, local);
                }

                let eval =
                    eval_multi_query(idx, &q_views, exclusions, &fit_view, config, &mut scratch);
                evaluated_counter.fetch_add(1, Ordering::Relaxed);

                if config.consensus == ConsensusMode::ReciprocalRank
                    || eval.fused_score >= config.min_score
                {
                    local.push(eval);
                    if config.consensus != ConsensusMode::ReciprocalRank && !config.best_per_mol {
                        let cap = (config.top_k.max(64)) * 8;
                        if local.len() >= cap {
                            local.sort_by(|a, b| b.fused_score.total_cmp(&a.fused_score));
                            local.truncate(config.top_k.max(1));
                        }
                    }
                }
                (scratch, local)
            },
        )
        .map(|(_, local)| local)
        .reduce(Vec::new, |mut acc, mut b| {
            acc.append(&mut b);
            acc
        });

    finalize_multi_hits(
        all_candidates,
        queries,
        |idx| {
            (
                store.conformer_name(idx).to_string(),
                store.molecule_name(idx).to_string(),
                records[idx].mol_id,
                store.orig_to_canonical(idx),
            )
        },
        config,
        n as u64,
        evaluated_counter.load(Ordering::Relaxed),
        pruned_counter.load(Ordering::Relaxed),
        t0.elapsed().as_secs_f64(),
    )
}

/// Screens a single query `ConformerRep` against an in-memory slice of `ConformerRep`s in parallel.
pub fn screen_slice(
    query: &ConformerRep,
    library: &[ConformerRep],
    config: &ScreenConfig,
) -> ScreenReport {
    screen_slice_multi(std::slice::from_ref(query), None, library, config)
}

/// Screens one or more query `ConformerRep`s (with optional per-query receptor exclusion volumes)
/// against an in-memory slice of `ConformerRep`s in parallel.
pub fn screen_slice_multi(
    queries: &[ConformerRep],
    exclusions: Option<&[Option<CanonicalExclusion>]>,
    library: &[ConformerRep],
    config: &ScreenConfig,
) -> ScreenReport {
    let t0 = Instant::now();
    if queries.is_empty() || library.is_empty() {
        return empty_report(library.len() as u64, t0.elapsed().as_secs_f64());
    }

    let n = library.len();
    let q_views: Vec<_> = queries.iter().map(|q| q.view()).collect();
    let pruned_counter = AtomicU64::new(0);
    let evaluated_counter = AtomicU64::new(0);

    let mut mol_ids: Vec<u32> = Vec::with_capacity(n);
    let mut map: HashMap<&str, u32> = HashMap::new();
    for c in library {
        let next = map.len() as u32;
        let id = *map.entry(c.mol_name.as_str()).or_insert(next);
        mol_ids.push(id);
    }

    let all_candidates: Vec<CandidateEval> = (0..n)
        .into_par_iter()
        .fold(
            || (AlignScratch::default(), Vec::<CandidateEval>::new()),
            |(mut scratch, mut local), idx| {
                let fit = &library[idx];
                if should_prune_multi(
                    &q_views,
                    fit.self_shape_overlap,
                    fit.self_color_overlap,
                    config,
                ) {
                    pruned_counter.fetch_add(1, Ordering::Relaxed);
                    return (scratch, local);
                }

                let eval =
                    eval_multi_query(idx, &q_views, exclusions, &fit.view(), config, &mut scratch);
                evaluated_counter.fetch_add(1, Ordering::Relaxed);

                if config.consensus == ConsensusMode::ReciprocalRank
                    || eval.fused_score >= config.min_score
                {
                    local.push(eval);
                }
                (scratch, local)
            },
        )
        .map(|(_, local)| local)
        .reduce(Vec::new, |mut acc, mut b| {
            acc.append(&mut b);
            acc
        });

    finalize_multi_hits(
        all_candidates,
        queries,
        |idx| {
            (
                library[idx].name.clone(),
                library[idx].mol_name.clone(),
                mol_ids[idx],
                library[idx].orig_to_canonical,
            )
        },
        config,
        n as u64,
        evaluated_counter.load(Ordering::Relaxed),
        pruned_counter.load(Ordering::Relaxed),
        t0.elapsed().as_secs_f64(),
    )
}

struct CandidateEval {
    idx: usize,
    best_q_idx: usize,
    fused_score: f32,
    best_scores: SimilarityScores,
    best_xform: RigidTransform,
    per_query_scores: Vec<f32>,
}

fn eval_multi_query(
    idx: usize,
    q_views: &[crate::gaussian::ConformerView<'_>],
    exclusions: Option<&[Option<CanonicalExclusion>]>,
    fit_view: &crate::gaussian::ConformerView<'_>,
    config: &ScreenConfig,
    scratch: &mut AlignScratch,
) -> CandidateEval {
    let mut best_q = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut best_scores = SimilarityScores::default();
    let mut best_xform = RigidTransform::identity();
    let mut sum_val = 0.0f32;
    let keep_per_q = config.consensus == ConsensusMode::ReciprocalRank && q_views.len() > 1;
    let mut per_query_scores = if keep_per_q {
        Vec::with_capacity(q_views.len())
    } else {
        Vec::new()
    };

    for (qi, qv) in q_views.iter().enumerate() {
        let excl = exclusions
            .and_then(|arr| arr.get(qi))
            .and_then(|o| o.as_ref());
        let res = align_conformers_with_exclusion(qv, fit_view, &config.align, excl, scratch);
        let val = config.align.rank_metric.extract(&res.scores)
            - config.align.clash_weight * res.scores.clash_score;
        sum_val += val;
        if keep_per_q {
            per_query_scores.push(val);
        }
        if val > best_val {
            best_val = val;
            best_q = qi;
            best_scores = res.scores;
            best_xform = res.canonical_transform;
        }
    }

    let fused_score = match config.consensus {
        ConsensusMode::Max | ConsensusMode::ReciprocalRank => best_val,
        ConsensusMode::Mean => sum_val / (q_views.len().max(1) as f32),
    };

    CandidateEval {
        idx,
        best_q_idx: best_q,
        fused_score,
        best_scores,
        best_xform,
        per_query_scores,
    }
}

#[inline]
fn should_prune_multi(
    q_views: &[crate::gaussian::ConformerView<'_>],
    fit_shape: f32,
    fit_color: f32,
    config: &ScreenConfig,
) -> bool {
    if !config.use_cauchy_schwarz_prefilter
        || config.min_score <= 0.0
        || config.consensus == ConsensusMode::ReciprocalRank
    {
        return false;
    }
    let mut max_ub = f32::NEG_INFINITY;
    let mut sum_ub = 0.0f32;
    for qv in q_views {
        let ub = upper_bound_for_metric(
            config.align.rank_metric,
            qv.self_shape_overlap,
            fit_shape,
            qv.self_color_overlap,
            fit_color,
        );
        if ub > max_ub {
            max_ub = ub;
        }
        sum_ub += ub;
    }
    let effective_ub = match config.consensus {
        ConsensusMode::Max => max_ub,
        ConsensusMode::Mean => sum_ub / (q_views.len().max(1) as f32),
        ConsensusMode::ReciprocalRank => f32::INFINITY,
    };
    effective_ub < config.min_score
}

#[allow(clippy::too_many_arguments)]
fn finalize_multi_hits<F>(
    mut candidates: Vec<CandidateEval>,
    queries: &[ConformerRep],
    meta_fn: F,
    config: &ScreenConfig,
    total_conformers: u64,
    conformers_evaluated: u64,
    conformers_pruned: u64,
    elapsed_secs: f64,
) -> ScreenReport
where
    F: Fn(usize) -> (String, String, u32, RigidTransform),
{
    // If Reciprocal Rank Fusion is selected with multiple queries, compute RRF scores across queries
    if config.consensus == ConsensusMode::ReciprocalRank
        && queries.len() > 1
        && !candidates.is_empty()
    {
        let n_cand = candidates.len();
        let mut rrf = vec![0.0f32; n_cand];
        let mut order: Vec<usize> = (0..n_cand).collect();
        for qi in 0..queries.len() {
            order.sort_by(|&a, &b| {
                let sa = candidates[a]
                    .per_query_scores
                    .get(qi)
                    .copied()
                    .unwrap_or(0.0);
                let sb = candidates[b]
                    .per_query_scores
                    .get(qi)
                    .copied()
                    .unwrap_or(0.0);
                sb.total_cmp(&sa)
            });
            for (rank0, &ci) in order.iter().enumerate() {
                rrf[ci] += 1.0 / (60.0 + (rank0 as f32) + 1.0);
            }
        }
        for (c, score) in candidates.iter_mut().zip(rrf) {
            c.fused_score = score;
        }
    }

    candidates.sort_by(|a, b| b.fused_score.total_cmp(&a.fused_score));

    let mut seen_mols: HashMap<u32, ()> = HashMap::new();
    let mut hits = Vec::with_capacity(config.top_k.min(candidates.len()));

    for c in candidates {
        let (conf_name, mol_name, mol_id, fit_orig_to_can) = meta_fn(c.idx);
        if config.best_per_mol && seen_mols.contains_key(&mol_id) {
            continue;
        }
        seen_mols.insert(mol_id, ());

        let q = &queries[c.best_q_idx];
        let orig_xform = q
            .orig_to_canonical
            .inverse()
            .compose(&c.best_xform)
            .compose(&fit_orig_to_can);

        hits.push(ScreenHit {
            rank: hits.len() + 1,
            conf_index: c.idx,
            conf_name,
            mol_name,
            mol_id,
            query_name: q.name.clone(),
            best_query_index: c.best_q_idx,
            rank_score: c.fused_score,
            scores: c.best_scores,
            transform: orig_xform,
        });

        if hits.len() >= config.top_k {
            break;
        }
    }

    let cps = if elapsed_secs > 1e-9 {
        total_conformers as f64 / elapsed_secs
    } else {
        0.0
    };

    ScreenReport {
        hits,
        total_conformers,
        conformers_evaluated,
        conformers_pruned,
        elapsed_secs,
        conformers_per_sec: cps,
    }
}

fn empty_report(total: u64, elapsed_secs: f64) -> ScreenReport {
    ScreenReport {
        hits: Vec::new(),
        total_conformers: total,
        conformers_evaluated: 0,
        conformers_pruned: 0,
        elapsed_secs,
        conformers_per_sec: 0.0,
    }
}

#[inline]
fn upper_bound_for_metric(metric: ScoreMetric, v_aa: f32, v_bb: f32, c_aa: f32, c_bb: f32) -> f32 {
    match metric {
        ScoreMetric::ShapeTanimoto => cauchy_schwarz_max_tanimoto(v_aa, v_bb) + 1e-4,
        ScoreMetric::ColorTanimoto => cauchy_schwarz_max_tanimoto(c_aa, c_bb) + 1e-4,
        ScoreMetric::TanimotoCombo => {
            cauchy_schwarz_max_tanimoto(v_aa, v_bb) + cauchy_schwarz_max_tanimoto(c_aa, c_bb) + 2e-4
        }
        _ => f32::INFINITY,
    }
}
