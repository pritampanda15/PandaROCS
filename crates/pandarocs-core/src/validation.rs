//! Virtual screening statistical validation metrics (DUD-E / LIT-PCBA standard):
//! - Exact ROC-AUC
//! - Exact BEDROC (Truchon & Bayly, J. Chem. Inf. Model. 2007, 47, 488-508) at alpha = 20.0 and 80.5
//! - Enrichment Factors (EF 0.5%, EF 1%, EF 5%, EF 10%)

use serde::{Deserialize, Serialize};

/// Comprehensive virtual screening benchmark metrics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EnrichmentMetrics {
    pub total: usize,
    pub actives: usize,
    pub decoys: usize,
    pub roc_auc: f64,
    pub bedroc_20: f64,
    pub bedroc_80_5: f64,
    pub ef_0_5: f64,
    pub ef_1: f64,
    pub ef_5: f64,
    pub ef_10: f64,
}

/// Computes ROC-AUC, BEDROC(20), BEDROC(80.5), and EF0.5%/1%/5%/10% from `(score, is_active)` pairs.
/// Higher scores are treated as better (descending rank order).
pub fn compute_enrichment(scored: &[(f32, bool)]) -> EnrichmentMetrics {
    let n = scored.len();
    let n_act = scored.iter().filter(|&&(_, a)| a).count();
    let n_dec = n.saturating_sub(n_act);

    if n == 0 || n_act == 0 || n_dec == 0 {
        return EnrichmentMetrics {
            total: n,
            actives: n_act,
            decoys: n_dec,
            roc_auc: 0.0,
            bedroc_20: 0.0,
            bedroc_80_5: 0.0,
            ef_0_5: 0.0,
            ef_1: 0.0,
            ef_5: 0.0,
            ef_10: 0.0,
        };
    }

    // Sort descending by score (stable tie handling)
    let mut ranked = scored.to_vec();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));

    let roc_auc = compute_roc_auc(&ranked, n_act, n_dec);
    let bedroc_20 = compute_bedroc(&ranked, n_act, 20.0);
    let bedroc_80_5 = compute_bedroc(&ranked, n_act, 80.5);

    let ef_0_5 = compute_ef(&ranked, n_act, 0.005);
    let ef_1 = compute_ef(&ranked, n_act, 0.01);
    let ef_5 = compute_ef(&ranked, n_act, 0.05);
    let ef_10 = compute_ef(&ranked, n_act, 0.10);

    EnrichmentMetrics {
        total: n,
        actives: n_act,
        decoys: n_dec,
        roc_auc,
        bedroc_20,
        bedroc_80_5,
        ef_0_5,
        ef_1,
        ef_5,
        ef_10,
    }
}

fn compute_roc_auc(ranked: &[(f32, bool)], n_act: usize, n_dec: usize) -> f64 {
    let mut tp = 0.0f64;
    let mut fp = 0.0f64;
    let mut prev_tp = 0.0f64;
    let mut prev_fp = 0.0f64;
    let mut area = 0.0f64;
    let inv_act = 1.0 / (n_act as f64);
    let inv_dec = 1.0 / (n_dec as f64);

    let mut i = 0;
    while i < ranked.len() {
        let score = ranked[i].0;
        while i < ranked.len() && (ranked[i].0 - score).abs() <= 1e-12 {
            if ranked[i].1 {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            i += 1;
        }
        // Trapezoidal area for tied score group
        area += (fp - prev_fp) * inv_dec * 0.5 * (tp + prev_tp) * inv_act;
        prev_tp = tp;
        prev_fp = fp;
    }
    area.clamp(0.0, 1.0)
}

/// Exact discrete Truchon & Bayly (2007) Boltzmann-Enhanced Discrimination of ROC (BEDROC).
pub fn compute_bedroc(ranked: &[(f32, bool)], n_act: usize, alpha: f64) -> f64 {
    let n = ranked.len() as f64;
    let na = n_act as f64;
    let ra = na / n;
    if ra <= 0.0 || ra >= 1.0 || alpha <= 0.0 {
        return 0.0;
    }

    let mut s = 0.0f64;
    for (idx, &(_, is_active)) in ranked.iter().enumerate() {
        if is_active {
            let r_i = (idx as f64 + 1.0) / n;
            s += (-alpha * r_i).exp();
        }
    }

    // Exact discrete geometric series bounds for S_max (ranks 1..=na) and S_min (ranks N-na+1..=N):
    // S_max = exp(-alpha/N) * (1 - exp(-alpha*Ra)) / (1 - exp(-alpha/N))
    // S_min = exp(-alpha*(1-Ra)) * S_max
    let step_exp = (-alpha / n).exp();
    let s_max = step_exp * (1.0 - (-alpha * ra).exp()) / (1.0 - step_exp);
    let s_min = (-alpha * (1.0 - ra)).exp() * s_max;

    let denom = s_max - s_min;
    if denom.abs() < 1e-15 {
        0.0
    } else {
        ((s - s_min) / denom).clamp(0.0, 1.0)
    }
}

fn compute_ef(ranked: &[(f32, bool)], n_act: usize, frac: f64) -> f64 {
    let n = ranked.len();
    let top_n = ((n as f64) * frac).ceil().max(1.0) as usize;
    let top_n = top_n.min(n);
    let hits_top = ranked[..top_n].iter().filter(|&&(_, a)| a).count() as f64;
    let expected = (n_act as f64) * (top_n as f64 / n as f64);
    if expected <= 1e-12 {
        0.0
    } else {
        hits_top / expected
    }
}
