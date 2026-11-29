//! 3D-ROCS Gaussian Process Potency Predictor (`pIC50`, `IC50`, `ΔG`, uncertainty & applicability domain).
//!
//! Fits a positive-definite RBF Gaussian Process over 3D shape + pharmacophore similarity profiles
//! (and optional receptor pocket clash scores) with exact analytical Leave-One-Out Cross-Validation
//! (Rasmussen & Williams Eq. 5.12) for automatic hyperparameter tuning and honest reliability metrics.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{PandaRocsError, Result};
use crate::exclusion::CanonicalExclusion;
use crate::gaussian::{ConformerRep, ScoringParams};
use crate::molecule::Molecule;
use crate::optimizer::{
    align_conformers_with_exclusion, AlignConfig, AlignScratch, MultiStart, OptMode,
};

/// Applicability domain confidence tier based on 3D `TanimotoCombo` to nearest training ligand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApplicabilityDomain {
    /// Nearest training compound has TanimotoCombo >= 1.30 (high structural/pharmacophore overlap).
    High,
    /// Nearest training compound has TanimotoCombo in [0.95, 1.30).
    Moderate,
    /// Nearest training compound has TanimotoCombo < 0.95 (extrapolation; treat with caution).
    Low,
}

impl ApplicabilityDomain {
    pub fn as_str(self) -> &'static str {
        match self {
            ApplicabilityDomain::High => "High",
            ApplicabilityDomain::Moderate => "Moderate",
            ApplicabilityDomain::Low => "Low (Extrapolation)",
        }
    }
}

/// Cross-validated training point for observed-vs-predicted parity plots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QsarTrainPoint {
    pub name: String,
    pub observed_pic50: f32,
    pub loo_pred_pic50: f32,
    pub loo_uncertainty: f32,
}

/// Exact Leave-One-Out Cross-Validation (LOO-CV) diagnostics for a trained 3D-ROCS GP model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QsarCvMetrics {
    pub n_train: usize,
    pub loo_q2: f64,
    pub loo_rmse: f64,
    pub loo_mae: f64,
    pub spearman_rho: f64,
    pub y_mean: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub length_scale: f64,
    pub noise_var: f64,
    pub points: Vec<QsarTrainPoint>,
}

/// Predicted potency + uncertainty for a single aligned compound.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PotencyPrediction {
    pub name: String,
    /// Predicted pIC50 (`-log10(IC50 [M])`).
    pub pred_pic50: f32,
    /// GP posterior standard deviation `± sigma` in pIC50 log units.
    pub uncertainty_pic50: f32,
    /// Predicted IC50 in nanomolar (`10^(9 - pIC50)`).
    pub pred_ic50_nm: f64,
    /// Human-readable IC50 string (e.g., `"215 nM"`, `"1.4 µM"`).
    pub pred_ic50_display: String,
    /// Estimated ΔG in kcal/mol (`-1.364 * pIC50` at 298 K).
    pub pred_dg_kcal: f32,
    /// Name of the closest 3D neighbor in the training set.
    pub nearest_train_name: String,
    /// 3D TanimotoCombo to the nearest training compound.
    pub nearest_train_combo: f32,
    /// Confidence tier for applicability domain.
    pub applicability: ApplicabilityDomain,
    /// Optional clash score if evaluated inside a receptor pocket.
    pub clash_score: f32,
}

/// Trained 3D-ROCS Gaussian Process QSAR model.
#[derive(Debug, Clone)]
pub struct QsarModel {
    train_reps: Vec<ConformerRep>,
    train_features: Vec<Vec<f64>>,
    y_mean: f64,
    /// Posterior weights `alpha = (K + sigma_n^2 I)^{-1} (y - y_mean)`.
    alpha: Vec<f64>,
    /// Cholesky factor `L` of `K + sigma_n^2 I` (row-major `N x N`) for posterior variance.
    chol_l: Vec<f64>,
    length_scale: f64,
    signal_var: f64,
    noise_var: f64,
    align_cfg: AlignConfig,
    pub cv_metrics: QsarCvMetrics,
}

/// Formats an IC50 value in nanomolar into a concise medicinal-chemistry label.
pub fn format_ic50_nm(nm: f64) -> String {
    if !nm.is_finite() || nm <= 0.0 {
        return "—".to_string();
    }
    if nm < 1.0 {
        format!("{:.2} nM", nm)
    } else if nm < 100.0 {
        format!("{:.1} nM", nm)
    } else if nm < 1_000.0 {
        format!("{:.0} nM", nm)
    } else if nm < 100_000.0 {
        format!("{:.2} µM", nm / 1_000.0)
    } else if nm < 1_000_000.0 {
        format!("{:.0} µM", nm / 1_000.0)
    } else {
        format!("{:.1} mM", nm / 1_000_000.0)
    }
}

/// Extracts `pIC50` (`-log10(IC50 [M])`) from a molecule's SD tag properties.
/// Supports explicit `tag` override or automatic detection of `pIC50`, `pKi`, `IC50_nM`, `IC50_uM`, `Ki_nM`.
pub fn extract_pic50_from_molecule(mol: &Molecule, tag_hint: Option<&str>) -> Option<f64> {
    if let Some(tag) = tag_hint {
        if let Some(raw) = mol.properties.get(tag) {
            return parse_potency_value(tag, raw);
        }
        // Case-insensitive fallback
        let lower = tag.to_ascii_lowercase();
        for (k, v) in &mol.properties {
            if k.to_ascii_lowercase() == lower {
                return parse_potency_value(k, v);
            }
        }
    }

    const CANDIDATE_TAGS: [&str; 10] = [
        "pIC50", "PIC50", "pic50", "pKi", "PKI", "pEC50", "IC50_nM", "IC50_uM", "Ki_nM", "IC50",
    ];
    for key in CANDIDATE_TAGS {
        if let Some(raw) = mol.properties.get(key) {
            if let Some(val) = parse_potency_value(key, raw) {
                return Some(val);
            }
        }
    }
    None
}

fn parse_potency_value(key: &str, raw: &str) -> Option<f64> {
    let cleaned = raw
        .trim()
        .trim_start_matches(&['>', '<', '=', '~', ' '][..]);
    let num_str: String = cleaned
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
        .collect();
    let v = num_str.parse::<f64>().ok()?;
    if !v.is_finite() {
        return None;
    }
    let kl = key.to_ascii_lowercase();
    let rl = raw.to_ascii_lowercase();
    if kl.starts_with("pic") || kl.starts_with("pki") || kl.starts_with("pec") {
        Some(v)
    } else if kl.contains("nm") || rl.contains("nm") {
        if v > 0.0 {
            Some(9.0 - v.log10())
        } else {
            None
        }
    } else if kl.contains("um") || kl.contains("µm") || rl.contains("um") || rl.contains("µm") {
        if v > 0.0 {
            Some(6.0 - v.log10())
        } else {
            None
        }
    } else if v > 15.0 {
        // Values > 15 are almost certainly nM concentrations rather than pIC50
        Some(9.0 - v.log10())
    } else {
        Some(v)
    }
}

impl QsarModel {
    /// Trains a 3D-ROCS Gaussian Process QSAR model from `(Molecule, pIC50)` pairs.
    /// Automatically tunes kernel length-scale and noise variance via exact analytical LOO-CV.
    pub fn fit(
        training_set: &[(Molecule, f64)],
        scoring: &ScoringParams,
        opt_mode: OptMode,
    ) -> Result<Self> {
        let n = training_set.len();
        if n < 4 {
            return Err(PandaRocsError::InvalidConfig(format!(
                "3D-ROCS QSAR requires at least 4 labeled training ligands (got {n})"
            )));
        }

        let align_cfg = AlignConfig {
            opt_mode,
            starts: MultiStart::Four,
            scoring: scoring.clone(),
            ..AlignConfig::default()
        };

        let train_reps: Vec<ConformerRep> = training_set
            .iter()
            .map(|(m, _)| ConformerRep::from_molecule(m, scoring))
            .collect::<Result<Vec<_>>>()?;

        let y_vals: Vec<f64> = training_set.iter().map(|&(_, y)| y).collect();
        let y_mean = y_vals.iter().sum::<f64>() / (n as f64);
        let y_centered: Vec<f64> = y_vals.iter().map(|&y| y - y_mean).collect();
        let y_var = (y_centered.iter().map(|d| d * d).sum::<f64>() / (n as f64)).max(0.05);

        // Compute symmetric N x N pairwise 3D Shape & Color similarity profiles in parallel!
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
            .collect();

        let pair_scores: Vec<(usize, usize, f64, f64)> = pairs
            .par_iter()
            .map_init(AlignScratch::default, |scratch, &(i, j)| {
                let res = align_conformers_with_exclusion(
                    &train_reps[i].view(),
                    &train_reps[j].view(),
                    &align_cfg,
                    None,
                    scratch,
                );
                (
                    i,
                    j,
                    res.scores.shape_tanimoto as f64,
                    res.scores.color_tanimoto as f64,
                )
            })
            .collect();

        let mut s_mat = vec![vec![0.0f64; n]; n];
        let mut c_mat = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            s_mat[i][i] = 1.0;
            c_mat[i][i] = 1.0;
        }
        for (i, j, st, ct) in pair_scores {
            s_mat[i][j] = st;
            s_mat[j][i] = st;
            c_mat[i][j] = ct;
            c_mat[j][i] = ct;
        }

        // Empirical 3D-ROCS kernel embedding: phi(i) = [ShapeTanimoto_i1..iN, 1.25 * ColorTanimoto_i1..iN]
        // (Color slightly upweighted because pharmacophore matches drive potency cliffs!)
        let mut train_features: Vec<Vec<f64>> = Vec::with_capacity(n);
        for (s_row, c_row) in s_mat.iter().zip(c_mat.iter()) {
            let mut feat = Vec::with_capacity(2 * n);
            feat.extend_from_slice(s_row);
            feat.extend(c_row.iter().map(|&v| 1.25 * v));
            train_features.push(feat);
        }

        // Precompute pairwise squared Euclidean distances in embedding space
        let mut d2_mat = vec![0.0f64; n * n];
        let mut mean_d2 = 0.0f64;
        let mut cnt = 0usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let d2 = sq_dist(&train_features[i], &train_features[j]);
                d2_mat[i * n + j] = d2;
                d2_mat[j * n + i] = d2;
                mean_d2 += d2;
                cnt += 1;
            }
        }
        let base_scale = (mean_d2 / cnt.max(1) as f64).sqrt().max(0.25);

        // Exact analytical LOO-CV grid search over (length_scale, noise_ratio)
        let ls_multipliers = [0.35, 0.55, 0.80, 1.15, 1.60, 2.30];
        let noise_ratios = [0.02, 0.05, 0.10, 0.20, 0.35];

        let mut best_rmse = f64::INFINITY;
        let mut best_ls = base_scale;
        let mut best_noise = 0.08 * y_var;
        let mut best_alpha = vec![0.0f64; n];
        let mut best_chol = vec![0.0f64; n * n];
        let mut best_loo_preds = vec![y_mean; n];
        let mut best_loo_stds = vec![y_var.sqrt(); n];

        for &lm in &ls_multipliers {
            let ls = base_scale * lm;
            let inv_2l2 = 0.5 / (ls * ls);
            for &nr in &noise_ratios {
                let noise_var = (nr * y_var).max(1e-4);
                let mut k_mat = vec![0.0f64; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let mut v = y_var * (-d2_mat[i * n + j] * inv_2l2).exp();
                        if i == j {
                            v += noise_var;
                        }
                        k_mat[i * n + j] = v;
                    }
                }

                let chol = match cholesky_decompose(&k_mat, n) {
                    Some(l) => l,
                    None => continue,
                };
                let alpha = cholesky_solve(&chol, &y_centered, n);
                let k_inv_diag = cholesky_inv_diag(&chol, n);

                let mut sq_err = 0.0f64;
                let mut loo_preds = Vec::with_capacity(n);
                let mut loo_stds = Vec::with_capacity(n);
                for i in 0..n {
                    let diag = k_inv_diag[i].max(1e-12);
                    let pred_i = y_vals[i] - alpha[i] / diag;
                    let std_i = (1.0 / diag).sqrt();
                    let err = pred_i - y_vals[i];
                    sq_err += err * err;
                    loo_preds.push(pred_i);
                    loo_stds.push(std_i);
                }
                let rmse = (sq_err / (n as f64)).sqrt();
                if rmse < best_rmse {
                    best_rmse = rmse;
                    best_ls = ls;
                    best_noise = noise_var;
                    best_alpha = alpha;
                    best_chol = chol;
                    best_loo_preds = loo_preds;
                    best_loo_stds = loo_stds;
                }
            }
        }

        // Compute honest LOO-CV summary metrics
        let ss_tot: f64 = y_centered.iter().map(|d| d * d).sum();
        let ss_res: f64 = y_vals
            .iter()
            .zip(best_loo_preds.iter())
            .map(|(obs, pred)| (obs - pred).powi(2))
            .sum();
        let loo_q2 = if ss_tot > 1e-12 {
            1.0 - ss_res / ss_tot
        } else {
            0.0
        };
        let loo_mae = y_vals
            .iter()
            .zip(best_loo_preds.iter())
            .map(|(obs, pred)| (obs - pred).abs())
            .sum::<f64>()
            / (n as f64);
        let spearman_rho = spearman_rank_corr(&y_vals, &best_loo_preds);

        let points = (0..n)
            .map(|i| QsarTrainPoint {
                name: train_reps[i].name.clone(),
                observed_pic50: y_vals[i] as f32,
                loo_pred_pic50: best_loo_preds[i] as f32,
                loo_uncertainty: best_loo_stds[i] as f32,
            })
            .collect();

        let y_min = y_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let y_max = y_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        Ok(Self {
            train_reps,
            train_features,
            y_mean,
            alpha: best_alpha,
            chol_l: best_chol,
            length_scale: best_ls,
            signal_var: y_var,
            noise_var: best_noise,
            align_cfg,
            cv_metrics: QsarCvMetrics {
                n_train: n,
                loo_q2,
                loo_rmse: best_rmse,
                loo_mae,
                spearman_rho,
                y_mean,
                y_min,
                y_max,
                length_scale: best_ls,
                noise_var: best_noise,
                points,
            },
        })
    }

    /// Fits a 3D-ROCS GP model directly from a slice of SDF/MOL2 molecules carrying potency SD tags.
    pub fn fit_from_molecules(
        molecules: &[Molecule],
        tag_hint: Option<&str>,
        scoring: &ScoringParams,
        opt_mode: OptMode,
    ) -> Result<Self> {
        let labeled: Vec<(Molecule, f64)> = molecules
            .iter()
            .filter_map(|m| extract_pic50_from_molecule(m, tag_hint).map(|y| (m.clone(), y)))
            .collect();
        if labeled.len() < 4 {
            return Err(PandaRocsError::InvalidConfig(format!(
                "found only {} molecules with valid potency tags (expected >= 4 with e.g. <pIC50> or <IC50_nM>)",
                labeled.len()
            )));
        }
        Self::fit(&labeled, scoring, opt_mode)
    }

    /// Predicts `pIC50`, `IC50`, `ΔG`, GP uncertainty, and applicability domain for a batch of candidate conformers.
    pub fn predict_conformers(
        &self,
        candidates: &[ConformerRep],
        clash_scores: Option<&[f32]>,
        exclusion: Option<&CanonicalExclusion>,
    ) -> Vec<PotencyPrediction> {
        let n = self.train_reps.len();
        let inv_2l2 = 0.5 / (self.length_scale * self.length_scale);

        candidates
            .par_iter()
            .enumerate()
            .map_init(AlignScratch::default, |scratch, (idx, cand)| {
                let mut feat = Vec::with_capacity(2 * n);
                let mut best_combo = -1.0f32;
                let mut best_name = String::new();
                let mut c_scores = Vec::with_capacity(n);

                for tr in &self.train_reps {
                    let res = align_conformers_with_exclusion(
                        &tr.view(),
                        &cand.view(),
                        &self.align_cfg,
                        exclusion,
                        scratch,
                    );
                    feat.push(res.scores.shape_tanimoto as f64);
                    c_scores.push(1.25 * res.scores.color_tanimoto as f64);
                    if res.scores.tanimoto_combo > best_combo {
                        best_combo = res.scores.tanimoto_combo;
                        best_name = tr.name.clone();
                    }
                }
                feat.extend_from_slice(&c_scores);

                // Kernel vector k_* between candidate and each training compound
                let mut k_star = Vec::with_capacity(n);
                for tf in &self.train_features {
                    let d2 = sq_dist(&feat, tf);
                    k_star.push(self.signal_var * (-d2 * inv_2l2).exp());
                }

                // Posterior mean: mu = y_mean + k_*^T alpha
                let mut mu = self.y_mean
                    + k_star
                        .iter()
                        .zip(self.alpha.iter())
                        .map(|(&k, &a)| k * a)
                        .sum::<f64>();

                // Steric pocket clash penalty (penalizes candidates that physically clash into protein wall)
                let clash = clash_scores
                    .and_then(|s| s.get(idx).copied())
                    .unwrap_or(0.0);
                if clash > 0.05 {
                    mu -= 3.5 * ((clash - 0.05) as f64);
                }

                // Posterior variance: var = k(x*,x*) + noise_var - ||L^{-1} k_*||^2
                let v = forward_subst(&self.chol_l, &k_star, n);
                let v_norm2: f64 = v.iter().map(|x| x * x).sum();
                let post_var = (self.signal_var + self.noise_var - v_norm2).max(1e-4);
                let std = post_var.sqrt();

                let pred_ic50_nm = 10.0f64.powf(9.0 - mu);
                let pred_dg = (-1.364 * mu) as f32;
                let applicability = if best_combo >= 1.30 {
                    ApplicabilityDomain::High
                } else if best_combo >= 0.95 {
                    ApplicabilityDomain::Moderate
                } else {
                    ApplicabilityDomain::Low
                };

                PotencyPrediction {
                    name: cand.name.clone(),
                    pred_pic50: mu as f32,
                    uncertainty_pic50: std as f32,
                    pred_ic50_nm,
                    pred_ic50_display: format_ic50_nm(pred_ic50_nm),
                    pred_dg_kcal: pred_dg,
                    nearest_train_name: best_name,
                    nearest_train_combo: best_combo.max(0.0),
                    applicability,
                    clash_score: clash,
                }
            })
            .collect()
    }

    /// Convenience wrapper predicting potency directly for a slice of `Molecule`s.
    pub fn predict_molecules(
        &self,
        molecules: &[Molecule],
        clash_scores: Option<&[f32]>,
    ) -> Result<Vec<PotencyPrediction>> {
        let reps: Vec<ConformerRep> = molecules
            .iter()
            .map(|m| ConformerRep::from_molecule(m, &self.align_cfg.scoring))
            .collect::<Result<Vec<_>>>()?;
        Ok(self.predict_conformers(&reps, clash_scores, None))
    }
}

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

/// Cholesky decomposition `A = L * L^T` for an `n x n` SPD matrix stored row-major.
fn cholesky_decompose(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-14 || !sum.is_finite() {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Forward substitution solving `L * y = b`.
fn forward_subst(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    y
}

/// Solves `(L * L^T) * x = b`.
fn cholesky_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let y = forward_subst(l, b, n);
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    x
}

/// Computes the diagonal of `(L * L^T)^{-1}` via `diag((L^{-1})^T L^{-1})`.
fn cholesky_inv_diag(l: &[f64], n: usize) -> Vec<f64> {
    let mut diag = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    for i in 0..n {
        e.fill(0.0);
        e[i] = 1.0;
        let v = forward_subst(l, &e, n);
        diag[i] = v.iter().map(|x| x * x).sum();
    }
    diag
}

fn spearman_rank_corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 || b.len() != n {
        return 0.0;
    }
    let ra = fractional_ranks(a);
    let rb = fractional_ranks(b);
    let ma = ra.iter().sum::<f64>() / (n as f64);
    let mb = rb.iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for i in 0..n {
        let xa = ra[i] - ma;
        let xb = rb[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

fn fractional_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
    let mut ranks = vec![0.0f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && (vals[idx[j + 1]] - vals[idx[i]]).abs() < 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j) as f64) + 1.0;
        for &k in &idx[i..=j] {
            ranks[k] = avg_rank;
        }
        i = j + 1;
    }
    ranks
}
