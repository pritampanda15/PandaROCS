//! Multi-threaded `rayon` virtual screening engine with exact Cauchy-Schwarz prefiltering
//! and bounded top-K hit collection.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::gaussian::{cauchy_schwarz_max_tanimoto, ConformerRep};
use crate::math::RigidTransform;
use crate::optimizer::{
    align_conformers, AlignConfig, AlignScratch, ScoreMetric, SimilarityScores,
};
use crate::store::ProdbStore;

/// Screening options controlling filtering, deduplication, and ranking.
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
    /// that cannot mathematically reach `min_score` (or the current top-k cutoff).
    pub use_cauchy_schwarz_prefilter: bool,
}

impl Default for ScreenConfig {
    fn default() -> Self {
        Self {
            align: AlignConfig::default(),
            top_k: 100,
            min_score: 0.0,
            best_per_mol: true,
            use_cauchy_schwarz_prefilter: true,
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
    pub rank_score: f32,
    pub scores: SimilarityScores,
    /// Rigid transform mapping original conformer coordinates into query's original frame.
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

/// Screens a query `ConformerRep` against a memory-mapped `ProdbStore` in parallel across all CPU cores.
pub fn screen_prodb(
    query: &ConformerRep,
    store: &ProdbStore,
    config: &ScreenConfig,
) -> ScreenReport {
    let t0 = Instant::now();
    let n = store.len();
    let q_view = query.view();
    let records = store.records();
    let pruned_counter = AtomicU64::new(0);
    let evaluated_counter = AtomicU64::new(0);

    // Parallel fold + reduce over mmap'd records with thread-local scratch & candidate buffers
    let all_candidates: Vec<(usize, SimilarityScores, RigidTransform)> = (0..n)
        .into_par_iter()
        .fold(
            || {
                (
                    AlignScratch::default(),
                    Vec::<(usize, SimilarityScores, RigidTransform)>::new(),
                )
            },
            |(mut scratch, mut local), idx| {
                let rec = &records[idx];

                // Exact mathematically guaranteed zero-false-negative Cauchy-Schwarz upper bound
                if config.use_cauchy_schwarz_prefilter && config.min_score > 0.0 {
                    let ub = upper_bound_for_metric(
                        config.align.rank_metric,
                        q_view.self_shape_overlap,
                        rec.self_shape_overlap,
                        q_view.self_color_overlap,
                        rec.self_color_overlap,
                    );
                    if ub < config.min_score {
                        pruned_counter.fetch_add(1, Ordering::Relaxed);
                        return (scratch, local);
                    }
                }

                let fit_view = store.conformer_view(idx);
                let res = align_conformers(&q_view, &fit_view, &config.align, &mut scratch);
                evaluated_counter.fetch_add(1, Ordering::Relaxed);

                let score = config.align.rank_metric.extract(&res.scores);
                if score >= config.min_score {
                    local.push((idx, res.scores, res.canonical_transform));
                    // Keep thread-local buffer bounded when screening millions of conformers
                    let cap = (config.top_k.max(64)) * 8;
                    if local.len() >= cap && !config.best_per_mol {
                        local.sort_by(|a, b| {
                            let sa = config.align.rank_metric.extract(&a.1);
                            let sb = config.align.rank_metric.extract(&b.1);
                            sb.total_cmp(&sa)
                        });
                        local.truncate(config.top_k.max(1));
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

    finalize_hits(
        all_candidates,
        query,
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

/// Screens a query `ConformerRep` against an in-memory slice of `ConformerRep`s in parallel.
pub fn screen_slice(
    query: &ConformerRep,
    library: &[ConformerRep],
    config: &ScreenConfig,
) -> ScreenReport {
    let t0 = Instant::now();
    let n = library.len();
    let q_view = query.view();
    let pruned_counter = AtomicU64::new(0);
    let evaluated_counter = AtomicU64::new(0);

    // Assign deterministic mol_ids for best_per_mol deduplication
    let mut mol_ids: Vec<u32> = Vec::with_capacity(n);
    let mut map: HashMap<&str, u32> = HashMap::new();
    for c in library {
        let next = map.len() as u32;
        let id = *map.entry(c.mol_name.as_str()).or_insert(next);
        mol_ids.push(id);
    }

    let all_candidates: Vec<(usize, SimilarityScores, RigidTransform)> = (0..n)
        .into_par_iter()
        .fold(
            || {
                (
                    AlignScratch::default(),
                    Vec::<(usize, SimilarityScores, RigidTransform)>::new(),
                )
            },
            |(mut scratch, mut local), idx| {
                let fit = &library[idx];
                if config.use_cauchy_schwarz_prefilter && config.min_score > 0.0 {
                    let ub = upper_bound_for_metric(
                        config.align.rank_metric,
                        q_view.self_shape_overlap,
                        fit.self_shape_overlap,
                        q_view.self_color_overlap,
                        fit.self_color_overlap,
                    );
                    if ub < config.min_score {
                        pruned_counter.fetch_add(1, Ordering::Relaxed);
                        return (scratch, local);
                    }
                }

                let res = align_conformers(&q_view, &fit.view(), &config.align, &mut scratch);
                evaluated_counter.fetch_add(1, Ordering::Relaxed);

                let score = config.align.rank_metric.extract(&res.scores);
                if score >= config.min_score {
                    local.push((idx, res.scores, res.canonical_transform));
                }
                (scratch, local)
            },
        )
        .map(|(_, local)| local)
        .reduce(Vec::new, |mut acc, mut b| {
            acc.append(&mut b);
            acc
        });

    finalize_hits(
        all_candidates,
        query,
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

#[allow(clippy::too_many_arguments)]
fn finalize_hits<F>(
    mut candidates: Vec<(usize, SimilarityScores, RigidTransform)>,
    query: &ConformerRep,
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
    candidates.sort_by(|a, b| {
        let sa = config.align.rank_metric.extract(&a.1);
        let sb = config.align.rank_metric.extract(&b.1);
        sb.total_cmp(&sa)
    });

    let mut seen_mols: HashMap<u32, ()> = HashMap::new();
    let mut hits = Vec::with_capacity(config.top_k.min(candidates.len()));

    for (idx, scores, can_xform) in candidates {
        let (conf_name, mol_name, mol_id, fit_orig_to_can) = meta_fn(idx);
        if config.best_per_mol && seen_mols.contains_key(&mol_id) {
            continue;
        }
        seen_mols.insert(mol_id, ());

        let orig_xform = query
            .orig_to_canonical
            .inverse()
            .compose(&can_xform)
            .compose(&fit_orig_to_can);

        hits.push(ScreenHit {
            rank: hits.len() + 1,
            conf_index: idx,
            conf_name,
            mol_name,
            mol_id,
            query_name: query.name.clone(),
            rank_score: config.align.rank_metric.extract(&scores),
            scores,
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

/// Exact Cauchy-Schwarz upper bound for Tanimoto-family metrics (returns infinity for Tversky
/// metrics where asymmetric weights could exceed Cauchy-Schwarz Tanimoto).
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
