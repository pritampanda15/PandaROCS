//! Analytical 7D Quaternion BFGS rigid-body optimizer and full ROCS similarity metric suite.

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::exclusion::CanonicalExclusion;
use crate::gaussian::{ConformerRep, ConformerView, ScoringParams};
use crate::math::{
    grad_quat_from_force_matrix, quat_normalize_f64, quat_to_mat3_f64, RigidTransform,
    CANONICAL_STARTS_10, CANONICAL_STARTS_4,
};
use crate::molecule::Molecule;
use crate::simd::{
    color_overlap_and_grad, color_overlap_only, exclusion_overlap_and_grad,
    shape_overlap_and_grad_simd,
};

/// Which objective the BFGS optimizer maximizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptMode {
    /// Optimize shape overlap only, then evaluate pharmacophore ("color") score at the shape-optimal pose.
    Shape,
    /// Jointly optimize Shape + Color TanimotoCombo (analogous to ROCS `-optchem true`).
    Combo,
}

/// Number of canonical multi-start orientations evaluated during alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MultiStart {
    /// 4 canonical inertial principal-axis orientations (ROCS default, fastest).
    Four,
    /// 10 orientations (4 inertial + 6 orthogonal 90-degree starts for globular/symmetric ligands).
    Ten,
}

/// Ranking metric used to pick the best start pose and rank screening hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScoreMetric {
    TanimotoCombo,
    ShapeTanimoto,
    ColorTanimoto,
    RefTverskyCombo,
    FitTverskyCombo,
    ShapeRefTversky,
    ShapeFitTversky,
}

impl ScoreMetric {
    pub fn extract(self, s: &SimilarityScores) -> f32 {
        match self {
            ScoreMetric::TanimotoCombo => s.tanimoto_combo,
            ScoreMetric::ShapeTanimoto => s.shape_tanimoto,
            ScoreMetric::ColorTanimoto => s.color_tanimoto,
            ScoreMetric::RefTverskyCombo => s.ref_tversky_combo,
            ScoreMetric::FitTverskyCombo => s.fit_tversky_combo,
            ScoreMetric::ShapeRefTversky => s.shape_ref_tversky,
            ScoreMetric::ShapeFitTversky => s.shape_fit_tversky,
        }
    }
}

/// Optimizer hyperparameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignConfig {
    pub opt_mode: OptMode,
    pub starts: MultiStart,
    pub rank_metric: ScoreMetric,
    /// Maximum BFGS iterations per starting pose.
    pub max_iters: usize,
    /// Gradient infinity-norm convergence tolerance.
    pub grad_tol: f64,
    /// Relative objective improvement convergence tolerance.
    pub rel_tol: f64,
    /// Optional fast-screen filter: evaluate all starts at iter 0, then optimize only the top `k` starts.
    /// `None` optimizes all starts (exact ROCS behavior).
    pub optimize_top_starts: Option<usize>,
    /// Steric clash penalty weight when a receptor `ExclusionVolume` is supplied (default 0.5).
    pub clash_weight: f32,
    /// Scoring & Gaussian parameters.
    pub scoring: ScoringParams,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            opt_mode: OptMode::Combo,
            starts: MultiStart::Four,
            rank_metric: ScoreMetric::TanimotoCombo,
            max_iters: 35,
            grad_tol: 1e-4,
            rel_tol: 1e-5,
            optimize_top_starts: None,
            clash_weight: 0.5,
            scoring: ScoringParams::default(),
        }
    }
}

/// Complete OpenEye ROCS-compatible similarity score breakdown.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SimilarityScores {
    pub shape_tanimoto: f32,
    pub color_tanimoto: f32,
    pub tanimoto_combo: f32,
    pub shape_ref_tversky: f32,
    pub shape_fit_tversky: f32,
    pub color_ref_tversky: f32,
    pub color_fit_tversky: f32,
    pub ref_tversky_combo: f32,
    pub fit_tversky_combo: f32,
    pub shape_overlap: f32,
    pub color_overlap: f32,
    /// Normalized receptor pocket steric clash score (0.0 when no exclusion volume is active).
    pub clash_score: f32,
}

impl SimilarityScores {
    #[allow(clippy::too_many_arguments)]
    pub fn from_overlaps(
        v_ab: f64,
        v_aa: f32,
        v_bb: f32,
        c_ab: f64,
        c_aa: f32,
        c_bb: f32,
        alpha: f32,
        beta: f32,
    ) -> Self {
        Self::from_overlaps_with_clash(v_ab, v_aa, v_bb, c_ab, c_aa, c_bb, 0.0, alpha, beta)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_overlaps_with_clash(
        v_ab: f64,
        v_aa: f32,
        v_bb: f32,
        c_ab: f64,
        c_aa: f32,
        c_bb: f32,
        clash_score: f32,
        alpha: f32,
        beta: f32,
    ) -> Self {
        let v_ab = v_ab.max(0.0) as f32;
        let c_ab = c_ab.max(0.0) as f32;

        let shape_tanimoto = tanimoto(v_ab, v_aa, v_bb);
        let color_tanimoto = tanimoto(c_ab, c_aa, c_bb);
        let shape_ref_tversky = tversky(v_ab, v_aa, v_bb, alpha, beta);
        let shape_fit_tversky = tversky(v_ab, v_aa, v_bb, beta, alpha);
        let color_ref_tversky = tversky(c_ab, c_aa, c_bb, alpha, beta);
        let color_fit_tversky = tversky(c_ab, c_aa, c_bb, beta, alpha);

        Self {
            shape_tanimoto,
            color_tanimoto,
            tanimoto_combo: shape_tanimoto + color_tanimoto,
            shape_ref_tversky,
            shape_fit_tversky,
            color_ref_tversky,
            color_fit_tversky,
            ref_tversky_combo: shape_ref_tversky + color_ref_tversky,
            fit_tversky_combo: shape_fit_tversky + color_fit_tversky,
            shape_overlap: v_ab,
            color_overlap: c_ab,
            clash_score: clash_score.max(0.0),
        }
    }
}

#[inline]
fn tanimoto(ab: f32, aa: f32, bb: f32) -> f32 {
    if aa <= 0.0 && bb <= 0.0 {
        return 0.0;
    }
    let denom = aa + bb - ab;
    if denom <= 1e-12 {
        0.0
    } else {
        (ab / denom).clamp(0.0, 1.0)
    }
}

#[inline]
fn tversky(ab: f32, aa: f32, bb: f32, alpha: f32, beta: f32) -> f32 {
    if aa <= 0.0 && bb <= 0.0 {
        return 0.0;
    }
    let denom = alpha * aa + beta * bb + (1.0 - alpha - beta) * ab;
    if denom <= 1e-12 {
        0.0
    } else {
        (ab / denom).clamp(0.0, 1.0)
    }
}

/// Result of aligning a fit conformer onto a reference conformer.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AlignResult {
    pub scores: SimilarityScores,
    /// Optimal rigid transformation in canonical frame (maps fit canonical -> ref canonical).
    pub canonical_transform: RigidTransform,
    /// Total BFGS iterations executed across all starts.
    pub iterations: u32,
}

impl AlignResult {
    /// Computes the full rigid transformation mapping original fit coordinates into the
    /// reference molecule's original coordinate frame:
    /// `T_orig = inv(ref.orig_to_canonical) * T_canonical * fit.orig_to_canonical`.
    pub fn original_frame_transform(
        &self,
        ref_orig_to_can: &RigidTransform,
        fit_orig_to_can: &RigidTransform,
    ) -> RigidTransform {
        ref_orig_to_can
            .inverse()
            .compose(&self.canonical_transform)
            .compose(fit_orig_to_can)
    }
}

/// Reusable thread-local scratch space for zero-allocation screening.
#[derive(Debug, Clone, Default)]
pub struct AlignScratch {
    start_scores: Vec<(usize, f64)>,
}

/// Evaluates the scalar maximization objective and its exact 7D analytical gradient
/// with respect to `theta = [qw, qx, qy, qz, tx, ty, tz]`.
///
/// For `OptMode::Shape`: maximizes `T_shape` (scaled via `V_AB / (V_AA + V_BB)` for well-conditioned BFGS).
/// For `OptMode::Combo`: maximizes `T_shape + T_color` using exact quotient-rule gradients!
pub fn eval_objective_and_grad(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    theta: &[f64; 7],
    config: &AlignConfig,
) -> (f64, [f64; 7], f64, f64) {
    let (obj, grad, v_ab, c_ab, _) =
        eval_objective_and_grad_with_exclusion(ref_conf, fit_conf, theta, config, None);
    (obj, grad, v_ab, c_ab)
}

/// Evaluates the scalar maximization objective (including optional receptor exclusion steric clash
/// penalty) and its exact 7D analytical gradient w.r.t. `theta = [qw, qx, qy, qz, tx, ty, tz]`.
pub fn eval_objective_and_grad_with_exclusion(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    theta: &[f64; 7],
    config: &AlignConfig,
    exclusion: Option<&CanonicalExclusion>,
) -> (f64, [f64; 7], f64, f64, f64) {
    let q = [theta[0], theta[1], theta[2], theta[3]];
    let (q_hat, _) = quat_normalize_f64(q);
    let rot = quat_to_mat3_f64(q_hat);
    let trans = [theta[4], theta[5], theta[6]];

    let s_og = shape_overlap_and_grad_simd(ref_conf, fit_conf, &rot, &trans);
    let v_aa = ref_conf.self_shape_overlap as f64;
    let v_bb = fit_conf.self_shape_overlap as f64;
    let v_ab = s_og.overlap;

    let s_sum = (v_aa + v_bb).max(1e-9);
    let s_den = (s_sum - v_ab).max(1e-9);
    let t_shape = v_ab / s_den;
    let dt_dv = s_sum / (s_den * s_den);

    let mut obj = t_shape;
    let mut g_force = [
        dt_dv * s_og.force[0],
        dt_dv * s_og.force[1],
        dt_dv * s_og.force[2],
    ];
    let mut g_torque = [[0.0f64; 3]; 3];
    for (r, row) in g_torque.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = dt_dv * s_og.torque_mat[r][c];
        }
    }

    let mut c_ab = 0.0f64;
    if config.opt_mode == OptMode::Combo && ref_conf.num_colors > 0 && fit_conf.num_colors > 0 {
        let c_og =
            color_overlap_and_grad(ref_conf, fit_conf, &rot, &trans, &config.scoring.color_ff);
        c_ab = c_og.overlap;
        let c_aa = ref_conf.self_color_overlap as f64;
        let c_bb = fit_conf.self_color_overlap as f64;
        let c_sum = c_aa + c_bb;
        if c_sum > 1e-9 {
            let c_den = (c_sum - c_ab).max(1e-9);
            let t_color = c_ab / c_den;
            let dt_dc = c_sum / (c_den * c_den);
            obj += t_color;
            g_force[0] += dt_dc * c_og.force[0];
            g_force[1] += dt_dc * c_og.force[1];
            g_force[2] += dt_dc * c_og.force[2];
            for (r, row) in g_torque.iter_mut().enumerate() {
                for (c, cell) in row.iter_mut().enumerate() {
                    *cell += dt_dc * c_og.torque_mat[r][c];
                }
            }
        }
    }

    let mut clash_norm = 0.0f64;
    if let Some(excl) = exclusion {
        if !excl.x.is_empty() && config.clash_weight > 0.0 {
            let e_og = exclusion_overlap_and_grad(excl, fit_conf, &rot, &trans);
            let inv_n = 1.0 / (fit_conf.num_atoms.max(1) as f64);
            clash_norm = e_og.overlap * inv_n;
            let w = (config.clash_weight as f64) * inv_n;
            obj -= w * e_og.overlap;
            g_force[0] -= w * e_og.force[0];
            g_force[1] -= w * e_og.force[1];
            g_force[2] -= w * e_og.force[2];
            for (r, row) in g_torque.iter_mut().enumerate() {
                for (c, cell) in row.iter_mut().enumerate() {
                    *cell -= w * e_og.torque_mat[r][c];
                }
            }
        }
    }

    let g_quat = grad_quat_from_force_matrix(&g_torque, q);

    let grad = [
        g_quat[0], g_quat[1], g_quat[2], g_quat[3], g_force[0], g_force[1], g_force[2],
    ];

    (obj, grad, v_ab, c_ab, clash_norm)
}

/// Runs a single-start 7D dense BFGS optimization maximizing the overlap objective.
fn bfgs_single_start(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    start_quat: [f64; 4],
    config: &AlignConfig,
    exclusion: Option<&CanonicalExclusion>,
) -> ([f64; 7], f64, f64, f64, u32) {
    // We minimize f(theta) = -obj(theta) + radial_penalty * (||q||^2 - 1)^2
    // The tiny radial penalty keeps ||q|| well-conditioned near 1 without biasing rotation.
    const PENALTY: f64 = 1e-3;

    let eval_min = |th: &[f64; 7]| -> (f64, [f64; 7], f64, f64, f64) {
        let (obj, g_obj, v_ab, c_ab, clash) =
            eval_objective_and_grad_with_exclusion(ref_conf, fit_conf, th, config, exclusion);
        let qn2 = th[0] * th[0] + th[1] * th[1] + th[2] * th[2] + th[3] * th[3];
        let diff = qn2 - 1.0;
        let f = -obj + PENALTY * diff * diff;
        let pen_scale = 4.0 * PENALTY * diff;
        let g = [
            -g_obj[0] + pen_scale * th[0],
            -g_obj[1] + pen_scale * th[1],
            -g_obj[2] + pen_scale * th[2],
            -g_obj[3] + pen_scale * th[3],
            -g_obj[4],
            -g_obj[5],
            -g_obj[6],
        ];
        (f, g, v_ab, c_ab, clash)
    };

    let mut x = [
        start_quat[0],
        start_quat[1],
        start_quat[2],
        start_quat[3],
        0.0,
        0.0,
        0.0,
    ];
    let (mut f, mut g, mut best_v, mut best_c, mut best_clash) = eval_min(&x);

    // 7x7 dense inverse Hessian approximation (392 bytes, stays entirely in L1 cache!)
    let mut h = [[0.0f64; 7]; 7];
    for (i, row) in h.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let mut iters = 0u32;
    for iter in 0..config.max_iters {
        let g_inf = g.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        if g_inf < config.grad_tol {
            break;
        }

        // Search direction p = -H * g
        let mut p = [0.0f64; 7];
        for i in 0..7 {
            let mut sum = 0.0;
            for j in 0..7 {
                sum += h[i][j] * g[j];
            }
            p[i] = -sum;
        }

        let mut dg = dot7(&p, &g);
        if dg >= 0.0 || !dg.is_finite() {
            // Reset Hessian to identity on non-descent direction
            h = [[0.0f64; 7]; 7];
            for i in 0..7 {
                h[i][i] = 1.0;
                p[i] = -g[i];
            }
            dg = dot7(&p, &g);
            if dg >= 0.0 {
                break;
            }
        }

        // Cap maximum step size for stability (prevents wild translation jumps)
        let p_norm = dot7(&p, &p).sqrt();
        let mut step = if p_norm > 2.5 { 2.5 / p_norm } else { 1.0 };

        // Backtracking Armijo line search
        let mut accepted = false;
        let mut x_new = x;
        let mut f_new = f;
        let mut g_new = g;
        let mut v_new = best_v;
        let mut c_new = best_c;
        let mut clash_new = best_clash;

        for _ in 0..10 {
            for i in 0..7 {
                x_new[i] = x[i] + step * p[i];
            }
            let (fn_, gn_, vn_, cn_, cln_) = eval_min(&x_new);
            if fn_ <= f + 1e-4 * step * dg {
                f_new = fn_;
                g_new = gn_;
                v_new = vn_;
                c_new = cn_;
                clash_new = cln_;
                accepted = true;
                break;
            }
            step *= 0.45;
        }

        if !accepted {
            break;
        }

        iters = (iter + 1) as u32;

        // BFGS inverse Hessian update
        let mut s = [0.0f64; 7];
        let mut y = [0.0f64; 7];
        for i in 0..7 {
            s[i] = x_new[i] - x[i];
            y[i] = g_new[i] - g[i];
        }

        let improvement = (f - f_new).abs();
        x = x_new;
        f = f_new;
        g = g_new;
        best_v = v_new;
        best_c = c_new;
        best_clash = clash_new;

        if improvement < config.rel_tol * (1.0 + f.abs()) && iter >= 4 {
            break;
        }

        let sy = dot7(&s, &y);
        if sy > 1e-12 {
            let rho = 1.0 / sy;
            // Compute Hy = H * y
            let mut hy = [0.0f64; 7];
            for i in 0..7 {
                let mut sum = 0.0;
                for j in 0..7 {
                    sum += h[i][j] * y[j];
                }
                hy[i] = sum;
            }
            let yhy = dot7(&y, &hy);
            let coef = rho * (1.0 + rho * yhy);
            for i in 0..7 {
                for j in 0..7 {
                    h[i][j] += coef * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                }
            }
        }
    }

    // Re-normalize final quaternion cleanly
    let (q_unit, _) = quat_normalize_f64([x[0], x[1], x[2], x[3]]);
    x[0] = q_unit[0];
    x[1] = q_unit[1];
    x[2] = q_unit[2];
    x[3] = q_unit[3];

    (x, best_v, best_c, best_clash, iters)
}

#[inline(always)]
fn dot7(a: &[f64; 7], b: &[f64; 7]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5] + a[6] * b[6]
}

/// Aligns two pre-canonicalized conformers using multi-start analytical quaternion BFGS.
pub fn align_conformers(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    config: &AlignConfig,
    scratch: &mut AlignScratch,
) -> AlignResult {
    align_conformers_with_exclusion(ref_conf, fit_conf, config, None, scratch)
}

/// Aligns two pre-canonicalized conformers with an optional receptor binding-pocket exclusion volume.
pub fn align_conformers_with_exclusion(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    config: &AlignConfig,
    exclusion: Option<&CanonicalExclusion>,
    scratch: &mut AlignScratch,
) -> AlignResult {
    let starts: &[[f64; 4]] = match config.starts {
        MultiStart::Four => &CANONICAL_STARTS_4,
        MultiStart::Ten => &CANONICAL_STARTS_10,
    };

    // Optional coarse ranking of starts before running BFGS (stack-allocated, zero heap allocations)
    let mut order = [0usize; 10];
    let mut num_to_run = starts.len();
    for (slot, val) in order.iter_mut().enumerate().take(num_to_run) {
        *val = slot;
    }

    if let Some(top_k) = config.optimize_top_starts {
        if top_k < starts.len() {
            scratch.start_scores.clear();
            for (idx, &q) in starts.iter().enumerate() {
                let th = [q[0], q[1], q[2], q[3], 0.0, 0.0, 0.0];
                let (obj, _, _, _, _) = eval_objective_and_grad_with_exclusion(
                    ref_conf, fit_conf, &th, config, exclusion,
                );
                scratch.start_scores.push((idx, obj));
            }
            scratch.start_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            num_to_run = top_k.max(1);
            for (slot, &(idx, _)) in scratch.start_scores.iter().take(num_to_run).enumerate() {
                order[slot] = idx;
            }
        }
    }

    let mut best_scores = SimilarityScores::default();
    let mut best_rank = f32::NEG_INFINITY;
    let mut best_transform = RigidTransform::identity();
    let mut total_iters = 0u32;

    for &idx in &order[..num_to_run] {
        let q0 = starts[idx];
        let (x_opt, v_ab, mut c_ab, clash, iters) =
            bfgs_single_start(ref_conf, fit_conf, q0, config, exclusion);
        total_iters += iters;

        // If we optimized shape-only, evaluate color overlap at the converged pose
        if config.opt_mode == OptMode::Shape && ref_conf.num_colors > 0 && fit_conf.num_colors > 0 {
            let rot = quat_to_mat3_f64([x_opt[0], x_opt[1], x_opt[2], x_opt[3]]);
            let trans = [x_opt[4], x_opt[5], x_opt[6]];
            c_ab = color_overlap_only(ref_conf, fit_conf, &rot, &trans, &config.scoring.color_ff);
        }

        let scores = SimilarityScores::from_overlaps_with_clash(
            v_ab,
            ref_conf.self_shape_overlap,
            fit_conf.self_shape_overlap,
            c_ab,
            ref_conf.self_color_overlap,
            fit_conf.self_color_overlap,
            clash as f32,
            config.scoring.tversky_alpha,
            config.scoring.tversky_beta,
        );

        let rank_val =
            config.rank_metric.extract(&scores) - config.clash_weight * scores.clash_score;
        if rank_val > best_rank {
            best_rank = rank_val;
            best_scores = scores;
            best_transform = RigidTransform {
                quat: [
                    x_opt[0] as f32,
                    x_opt[1] as f32,
                    x_opt[2] as f32,
                    x_opt[3] as f32,
                ],
                trans: [x_opt[4] as f32, x_opt[5] as f32, x_opt[6] as f32],
            };
        }
    }

    AlignResult {
        scores: best_scores,
        canonical_transform: best_transform,
        iterations: total_iters,
    }
}

/// High-level convenience API: aligns `fit` molecule onto `query` molecule, returning
/// both the `AlignResult` and the rigidly aligned copy of `fit` in `query`'s coordinate frame.
pub fn align_molecules(
    query: &Molecule,
    fit: &Molecule,
    config: &AlignConfig,
) -> Result<(AlignResult, Molecule)> {
    let ref_rep = ConformerRep::from_molecule(query, &config.scoring)?;
    let fit_rep = ConformerRep::from_molecule(fit, &config.scoring)?;

    let mut scratch = AlignScratch::default();
    let res = align_conformers(&ref_rep.view(), &fit_rep.view(), config, &mut scratch);
    let orig_xform =
        res.original_frame_transform(&ref_rep.orig_to_canonical, &fit_rep.orig_to_canonical);
    let mut aligned = fit.transformed(orig_xform.rotation_matrix(), orig_xform.trans);
    aligned
        .properties
        .insert("PandaROCS_Query".to_string(), query.name.clone());
    aligned.properties.insert(
        "PandaROCS_TanimotoCombo".to_string(),
        format!("{:.4}", res.scores.tanimoto_combo),
    );
    aligned.properties.insert(
        "PandaROCS_ShapeTanimoto".to_string(),
        format!("{:.4}", res.scores.shape_tanimoto),
    );
    aligned.properties.insert(
        "PandaROCS_ColorTanimoto".to_string(),
        format!("{:.4}", res.scores.color_tanimoto),
    );
    aligned.properties.insert(
        "PandaROCS_RefTverskyCombo".to_string(),
        format!("{:.4}", res.scores.ref_tversky_combo),
    );
    aligned.properties.insert(
        "PandaROCS_FitTverskyCombo".to_string(),
        format!("{:.4}", res.scores.fit_tversky_combo),
    );
    Ok((res, aligned))
}
