//! SIMD-accelerated analytical Gaussian volume overlap and rigid-body gradient kernels.
//!
//! Includes:
//! - Exact `f64` scalar reference kernel (for unit tests & gradient verification)
//! - Native ARM64 NEON (`float32x4_t`) fused overlap + gradient kernel
//! - Native x86_64 AVX2 + FMA (`__m256`) fused overlap + gradient kernel with runtime dispatch
//! - Portable auto-vectorizable `f32` fallback kernel

use std::f64::consts::PI;

use crate::exclusion::CanonicalExclusion;
use crate::gaussian::ConformerView;
use crate::molecule::{ColorForceField, ColorType};

/// Output of an overlap + gradient evaluation at a rigid pose `(R, t)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct OverlapGrad {
    /// Total Gaussian overlap `O_AB`.
    pub overlap: f64,
    /// Net translational gradient `dO/dt = sum_j dO/db_j`.
    pub force: [f64; 3],
    /// Force-position outer product `G[r][c] = sum_j (dO/db_j[r]) * b0_j[c]` for quaternion gradient.
    pub torque_mat: [[f64; 3]; 3],
}

/// Returns a human-readable string identifying the active SIMD backend on this CPU.
pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "ARM64 NEON (128-bit f32x4 FMA)"
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return "x86_64 AVX2 + FMA (256-bit f32x8)";
        }
        "x86_64 scalar/SSE2 f32"
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "Portable scalar f32"
    }
}

/// Exact `f64` analytical shape Gaussian overlap and rigid-body gradient.
/// Used as the gold-standard reference for testing SIMD kernels and BFGS gradients.
pub fn shape_overlap_and_grad_f64(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
) -> OverlapGrad {
    let na = ref_conf.num_atoms;
    let nb = fit_conf.num_atoms;

    let mut overlap = 0.0f64;
    let mut force = [0.0f64; 3];
    let mut torque_mat = [[0.0f64; 3]; 3];

    for j in 0..nb {
        let bx0 = fit_conf.atom_x[j] as f64;
        let by0 = fit_conf.atom_y[j] as f64;
        let bz0 = fit_conf.atom_z[j] as f64;
        let aj = fit_conf.atom_alpha[j] as f64;
        let pj = fit_conf.atom_amp[j] as f64;

        let bx = rot[0][0] * bx0 + rot[0][1] * by0 + rot[0][2] * bz0 + trans[0];
        let by = rot[1][0] * bx0 + rot[1][1] * by0 + rot[1][2] * bz0 + trans[1];
        let bz = rot[2][0] * bx0 + rot[2][1] * by0 + rot[2][2] * bz0 + trans[2];

        let mut fx = 0.0f64;
        let mut fy = 0.0f64;
        let mut fz = 0.0f64;

        for i in 0..na {
            let dx = bx - ref_conf.atom_x[i] as f64;
            let dy = by - ref_conf.atom_y[i] as f64;
            let dz = bz - ref_conf.atom_z[i] as f64;
            let d2 = dx * dx + dy * dy + dz * dz;

            let ai = ref_conf.atom_alpha[i] as f64;
            let a_sum = ai + aj;
            let delta = (ai * aj) / a_sum;
            let arg = -delta * d2;
            if arg > -22.0 {
                let pi_over_asum = PI / a_sum;
                let pref = (ref_conf.atom_amp[i] as f64) * pj * pi_over_asum * pi_over_asum.sqrt();
                let vij = pref * arg.exp();
                overlap += vij;

                let coeff = -2.0 * delta * vij;
                fx += coeff * dx;
                fy += coeff * dy;
                fz += coeff * dz;
            }
        }

        force[0] += fx;
        force[1] += fy;
        force[2] += fz;

        torque_mat[0][0] += fx * bx0;
        torque_mat[0][1] += fx * by0;
        torque_mat[0][2] += fx * bz0;
        torque_mat[1][0] += fy * bx0;
        torque_mat[1][1] += fy * by0;
        torque_mat[1][2] += fy * bz0;
        torque_mat[2][0] += fz * bx0;
        torque_mat[2][1] += fz * by0;
        torque_mat[2][2] += fz * bz0;
    }

    OverlapGrad {
        overlap,
        force,
        torque_mat,
    }
}

/// Dispatches to the fastest available SIMD backend (ARM64 NEON, x86_64 AVX2+FMA, or portable f32).
#[inline]
pub fn shape_overlap_and_grad_simd(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
) -> OverlapGrad {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all AArch64 targets.
        unsafe { shape_overlap_and_grad_neon(ref_conf, fit_conf, rot, trans) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were just checked at runtime.
            return unsafe { shape_overlap_and_grad_avx2(ref_conf, fit_conf, rot, trans) };
        }
        shape_overlap_and_grad_scalar_f32(ref_conf, fit_conf, rot, trans)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        shape_overlap_and_grad_scalar_f32(ref_conf, fit_conf, rot, trans)
    }
}

/// Portable fast `f32` fallback kernel (uses branchless padded arrays).
pub fn shape_overlap_and_grad_scalar_f32(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
) -> OverlapGrad {
    let na = ref_conf.num_atoms;
    let nb = fit_conf.num_atoms;
    let pi_f32 = std::f32::consts::PI;

    let r00 = rot[0][0] as f32;
    let r01 = rot[0][1] as f32;
    let r02 = rot[0][2] as f32;
    let r10 = rot[1][0] as f32;
    let r11 = rot[1][1] as f32;
    let r12 = rot[1][2] as f32;
    let r20 = rot[2][0] as f32;
    let r21 = rot[2][1] as f32;
    let r22 = rot[2][2] as f32;
    let tx = trans[0] as f32;
    let ty = trans[1] as f32;
    let tz = trans[2] as f32;

    let mut overlap = 0.0f64;
    let mut force = [0.0f64; 3];
    let mut torque_mat = [[0.0f64; 3]; 3];

    for j in 0..nb {
        let bx0 = fit_conf.atom_x[j];
        let by0 = fit_conf.atom_y[j];
        let bz0 = fit_conf.atom_z[j];
        let aj = fit_conf.atom_alpha[j];
        let pj = fit_conf.atom_amp[j];

        let bx = r00 * bx0 + r01 * by0 + r02 * bz0 + tx;
        let by = r10 * bx0 + r11 * by0 + r12 * bz0 + ty;
        let bz = r20 * bx0 + r21 * by0 + r22 * bz0 + tz;

        let mut ov_j = 0.0f32;
        let mut fx = 0.0f32;
        let mut fy = 0.0f32;
        let mut fz = 0.0f32;

        for i in 0..na {
            let dx = bx - ref_conf.atom_x[i];
            let dy = by - ref_conf.atom_y[i];
            let dz = bz - ref_conf.atom_z[i];
            let d2 = dx * dx + dy * dy + dz * dz;

            let ai = ref_conf.atom_alpha[i];
            let a_sum = ai + aj;
            let inv_asum = 1.0 / a_sum;
            let delta = ai * aj * inv_asum;
            let arg = -delta * d2;
            if arg > -20.0 {
                let ratio = pi_f32 * inv_asum;
                let pref = ref_conf.atom_amp[i] * pj * ratio * ratio.sqrt();
                let vij = pref * fast_exp_neg_f32(arg);
                ov_j += vij;
                let coeff = -2.0 * delta * vij;
                fx += coeff * dx;
                fy += coeff * dy;
                fz += coeff * dz;
            }
        }

        let fx64 = fx as f64;
        let fy64 = fy as f64;
        let fz64 = fz as f64;
        let bx0_64 = bx0 as f64;
        let by0_64 = by0 as f64;
        let bz0_64 = bz0 as f64;

        overlap += ov_j as f64;
        force[0] += fx64;
        force[1] += fy64;
        force[2] += fz64;

        torque_mat[0][0] += fx64 * bx0_64;
        torque_mat[0][1] += fx64 * by0_64;
        torque_mat[0][2] += fx64 * bz0_64;
        torque_mat[1][0] += fy64 * bx0_64;
        torque_mat[1][1] += fy64 * by0_64;
        torque_mat[1][2] += fy64 * bz0_64;
        torque_mat[2][0] += fz64 * bx0_64;
        torque_mat[2][1] += fz64 * by0_64;
        torque_mat[2][2] += fz64 * bz0_64;
    }

    OverlapGrad {
        overlap,
        force,
        torque_mat,
    }
}

/// Fast degree-5 minimax polynomial approximation to `exp(x)` for `x <= 0` (clamped at -20).
/// Relative accuracy `< 1e-6` across `[-20, 0]`.
#[inline(always)]
fn fast_exp_neg_f32(x: f32) -> f32 {
    if x <= -20.0 {
        return 0.0;
    }
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN2: f32 = std::f32::consts::LN_2;

    let z = x * LOG2_E;
    let n = z.round();
    let r = x - n * LN2; // |r| <= ln(2)/2

    // Degree-5 Taylor/minimax polynomial for exp(r) on [-0.35, 0.35]
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));

    let ni = (n as i32 + 127) << 23;
    let scale = f32::from_bits(ni as u32);
    p * scale
}

/// Native ARM64 NEON (`float32x4_t`) vectorized Gaussian overlap + analytical gradient kernel.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_exp_neg(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;

    let min_x = vdupq_n_f32(-20.0);
    let zero = vdupq_n_f32(0.0);
    let mask = vcgtq_f32(x, min_x);
    let xc = vmaxq_f32(x, min_x);

    let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
    let ln2 = vdupq_n_f32(std::f32::consts::LN_2);

    let z = vmulq_f32(xc, log2e);
    let n = vrndnq_f32(z);
    // r = xc - n * ln2
    let r = vfmsq_f32(xc, n, ln2);

    // Horner polynomial for exp(r)
    let c5 = vdupq_n_f32(0.008333334);
    let c4 = vdupq_n_f32(0.041666668);
    let c3 = vdupq_n_f32(0.16666667);
    let c2 = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);

    let mut p = vfmaq_f32(c4, c5, r);
    p = vfmaq_f32(c3, p, r);
    p = vfmaq_f32(c2, p, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);

    // 2^n via IEEE-754 exponent bit manipulation
    let ni = vcvtq_s32_f32(n);
    let bias = vdupq_n_s32(127);
    let exp_bits = vshlq_n_s32::<23>(vaddq_s32(ni, bias));
    let scale = vreinterpretq_f32_s32(exp_bits);

    let res = vmulq_f32(p, scale);
    vbslq_f32(mask, res, zero)
}

#[cfg(target_arch = "aarch64")]
unsafe fn shape_overlap_and_grad_neon(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
) -> OverlapGrad {
    use std::arch::aarch64::*;

    let na_pad = ref_conf.padded_atoms;
    let nb = fit_conf.num_atoms;

    let r00 = rot[0][0] as f32;
    let r01 = rot[0][1] as f32;
    let r02 = rot[0][2] as f32;
    let r10 = rot[1][0] as f32;
    let r11 = rot[1][1] as f32;
    let r12 = rot[1][2] as f32;
    let r20 = rot[2][0] as f32;
    let r21 = rot[2][1] as f32;
    let r22 = rot[2][2] as f32;
    let tx = trans[0] as f32;
    let ty = trans[1] as f32;
    let tz = trans[2] as f32;

    let pi_vec = vdupq_n_f32(std::f32::consts::PI);
    let neg_two = vdupq_n_f32(-2.0);

    let ax_ptr = ref_conf.atom_x.as_ptr();
    let ay_ptr = ref_conf.atom_y.as_ptr();
    let az_ptr = ref_conf.atom_z.as_ptr();
    let aa_ptr = ref_conf.atom_alpha.as_ptr();
    let ap_ptr = ref_conf.atom_amp.as_ptr();

    let mut overlap = 0.0f64;
    let mut force = [0.0f64; 3];
    let mut torque_mat = [[0.0f64; 3]; 3];

    for j in 0..nb {
        let bx0 = *fit_conf.atom_x.get_unchecked(j);
        let by0 = *fit_conf.atom_y.get_unchecked(j);
        let bz0 = *fit_conf.atom_z.get_unchecked(j);
        let aj = *fit_conf.atom_alpha.get_unchecked(j);
        let pj = *fit_conf.atom_amp.get_unchecked(j);

        let bx = r00 * bx0 + r01 * by0 + r02 * bz0 + tx;
        let by = r10 * bx0 + r11 * by0 + r12 * bz0 + ty;
        let bz = r20 * bx0 + r21 * by0 + r22 * bz0 + tz;

        let vbx = vdupq_n_f32(bx);
        let vby = vdupq_n_f32(by);
        let vbz = vdupq_n_f32(bz);
        let vaj = vdupq_n_f32(aj);
        let vpj = vdupq_n_f32(pj);

        let mut acc_ov = vdupq_n_f32(0.0);
        let mut acc_fx = vdupq_n_f32(0.0);
        let mut acc_fy = vdupq_n_f32(0.0);
        let mut acc_fz = vdupq_n_f32(0.0);

        let mut i = 0usize;
        while i < na_pad {
            let vax = vld1q_f32(ax_ptr.add(i));
            let vay = vld1q_f32(ay_ptr.add(i));
            let vaz = vld1q_f32(az_ptr.add(i));
            let vai = vld1q_f32(aa_ptr.add(i));
            let vpi = vld1q_f32(ap_ptr.add(i));

            let dx = vsubq_f32(vbx, vax);
            let dy = vsubq_f32(vby, vay);
            let dz = vsubq_f32(vbz, vaz);

            let mut d2 = vmulq_f32(dx, dx);
            d2 = vfmaq_f32(d2, dy, dy);
            d2 = vfmaq_f32(d2, dz, dz);

            let a_sum = vaddq_f32(vai, vaj);
            let ratio = vdivq_f32(pi_vec, a_sum);
            let delta = vdivq_f32(vmulq_f32(vai, vaj), a_sum);

            let arg = vnegq_f32(vmulq_f32(delta, d2));
            let e = neon_exp_neg(arg);

            let ratio_3_2 = vmulq_f32(ratio, vsqrtq_f32(ratio));
            let pref = vmulq_f32(vmulq_f32(vpi, vpj), ratio_3_2);
            let vij = vmulq_f32(pref, e);

            acc_ov = vaddq_f32(acc_ov, vij);
            let coeff = vmulq_f32(neg_two, vmulq_f32(delta, vij));
            acc_fx = vfmaq_f32(acc_fx, coeff, dx);
            acc_fy = vfmaq_f32(acc_fy, coeff, dy);
            acc_fz = vfmaq_f32(acc_fz, coeff, dz);

            i += 4;
        }

        let ov_j = vaddvq_f32(acc_ov) as f64;
        let fx = vaddvq_f32(acc_fx) as f64;
        let fy = vaddvq_f32(acc_fy) as f64;
        let fz = vaddvq_f32(acc_fz) as f64;

        let bx0_64 = bx0 as f64;
        let by0_64 = by0 as f64;
        let bz0_64 = bz0 as f64;

        overlap += ov_j;
        force[0] += fx;
        force[1] += fy;
        force[2] += fz;

        torque_mat[0][0] += fx * bx0_64;
        torque_mat[0][1] += fx * by0_64;
        torque_mat[0][2] += fx * bz0_64;
        torque_mat[1][0] += fy * bx0_64;
        torque_mat[1][1] += fy * by0_64;
        torque_mat[1][2] += fy * bz0_64;
        torque_mat[2][0] += fz * bx0_64;
        torque_mat[2][1] += fz * by0_64;
        torque_mat[2][2] += fz * bz0_64;
    }

    OverlapGrad {
        overlap,
        force,
        torque_mat,
    }
}

/// Native x86_64 AVX2 + FMA (`__m256`) vectorized Gaussian overlap + analytical gradient kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_exp_neg(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    let min_x = _mm256_set1_ps(-20.0);
    let zero = _mm256_setzero_ps();
    let mask = _mm256_cmp_ps::<_CMP_GT_OQ>(x, min_x);
    let xc = _mm256_max_ps(x, min_x);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);

    let z = _mm256_mul_ps(xc, log2e);
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(z);
    let r = _mm256_fnmadd_ps(n, ln2, xc);

    let c5 = _mm256_set1_ps(0.008333334);
    let c4 = _mm256_set1_ps(0.041666668);
    let c3 = _mm256_set1_ps(0.16666667);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    let ni = _mm256_cvtps_epi32(n);
    let bias = _mm256_set1_epi32(127);
    let exp_bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(ni, bias));
    let scale = _mm256_castsi256_ps(exp_bits);

    let res = _mm256_mul_ps(p, scale);
    _mm256_blendv_ps(zero, res, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let vlow = _mm256_castps256_ps128(v);
    let vhigh = _mm256_extractf128_ps::<1>(v);
    let vsum = _mm_add_ps(vlow, vhigh);
    let shuf = _mm_movehdup_ps(vsum);
    let sums = _mm_add_ps(vsum, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn shape_overlap_and_grad_avx2(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
) -> OverlapGrad {
    use std::arch::x86_64::*;

    let na_pad = ref_conf.padded_atoms;
    let nb = fit_conf.num_atoms;

    let r00 = rot[0][0] as f32;
    let r01 = rot[0][1] as f32;
    let r02 = rot[0][2] as f32;
    let r10 = rot[1][0] as f32;
    let r11 = rot[1][1] as f32;
    let r12 = rot[1][2] as f32;
    let r20 = rot[2][0] as f32;
    let r21 = rot[2][1] as f32;
    let r22 = rot[2][2] as f32;
    let tx = trans[0] as f32;
    let ty = trans[1] as f32;
    let tz = trans[2] as f32;

    let pi_vec = _mm256_set1_ps(std::f32::consts::PI);
    let neg_two = _mm256_set1_ps(-2.0);
    let neg_zero = _mm256_set1_ps(-0.0);

    let ax_ptr = ref_conf.atom_x.as_ptr();
    let ay_ptr = ref_conf.atom_y.as_ptr();
    let az_ptr = ref_conf.atom_z.as_ptr();
    let aa_ptr = ref_conf.atom_alpha.as_ptr();
    let ap_ptr = ref_conf.atom_amp.as_ptr();

    let mut overlap = 0.0f64;
    let mut force = [0.0f64; 3];
    let mut torque_mat = [[0.0f64; 3]; 3];

    for j in 0..nb {
        let bx0 = *fit_conf.atom_x.get_unchecked(j);
        let by0 = *fit_conf.atom_y.get_unchecked(j);
        let bz0 = *fit_conf.atom_z.get_unchecked(j);
        let aj = *fit_conf.atom_alpha.get_unchecked(j);
        let pj = *fit_conf.atom_amp.get_unchecked(j);

        let bx = r00 * bx0 + r01 * by0 + r02 * bz0 + tx;
        let by = r10 * bx0 + r11 * by0 + r12 * bz0 + ty;
        let bz = r20 * bx0 + r21 * by0 + r22 * bz0 + tz;

        let vbx = _mm256_set1_ps(bx);
        let vby = _mm256_set1_ps(by);
        let vbz = _mm256_set1_ps(bz);
        let vaj = _mm256_set1_ps(aj);
        let vpj = _mm256_set1_ps(pj);

        let mut acc_ov = _mm256_setzero_ps();
        let mut acc_fx = _mm256_setzero_ps();
        let mut acc_fy = _mm256_setzero_ps();
        let mut acc_fz = _mm256_setzero_ps();

        let mut i = 0usize;
        while i < na_pad {
            let vax = _mm256_loadu_ps(ax_ptr.add(i));
            let vay = _mm256_loadu_ps(ay_ptr.add(i));
            let vaz = _mm256_loadu_ps(az_ptr.add(i));
            let vai = _mm256_loadu_ps(aa_ptr.add(i));
            let vpi = _mm256_loadu_ps(ap_ptr.add(i));

            let dx = _mm256_sub_ps(vbx, vax);
            let dy = _mm256_sub_ps(vby, vay);
            let dz = _mm256_sub_ps(vbz, vaz);

            let mut d2 = _mm256_mul_ps(dx, dx);
            d2 = _mm256_fmadd_ps(dy, dy, d2);
            d2 = _mm256_fmadd_ps(dz, dz, d2);

            let a_sum = _mm256_add_ps(vai, vaj);
            let ratio = _mm256_div_ps(pi_vec, a_sum);
            let delta = _mm256_div_ps(_mm256_mul_ps(vai, vaj), a_sum);

            let arg = _mm256_xor_ps(_mm256_mul_ps(delta, d2), neg_zero);
            let e = avx2_exp_neg(arg);

            let ratio_3_2 = _mm256_mul_ps(ratio, _mm256_sqrt_ps(ratio));
            let pref = _mm256_mul_ps(_mm256_mul_ps(vpi, vpj), ratio_3_2);
            let vij = _mm256_mul_ps(pref, e);

            acc_ov = _mm256_add_ps(acc_ov, vij);
            let coeff = _mm256_mul_ps(neg_two, _mm256_mul_ps(delta, vij));
            acc_fx = _mm256_fmadd_ps(coeff, dx, acc_fx);
            acc_fy = _mm256_fmadd_ps(coeff, dy, acc_fy);
            acc_fz = _mm256_fmadd_ps(coeff, dz, acc_fz);

            i += 8;
        }

        let ov_j = hsum256_ps(acc_ov) as f64;
        let fx = hsum256_ps(acc_fx) as f64;
        let fy = hsum256_ps(acc_fy) as f64;
        let fz = hsum256_ps(acc_fz) as f64;

        let bx0_64 = bx0 as f64;
        let by0_64 = by0 as f64;
        let bz0_64 = bz0 as f64;

        overlap += ov_j;
        force[0] += fx;
        force[1] += fy;
        force[2] += fz;

        torque_mat[0][0] += fx * bx0_64;
        torque_mat[0][1] += fx * by0_64;
        torque_mat[0][2] += fx * bz0_64;
        torque_mat[1][0] += fy * bx0_64;
        torque_mat[1][1] += fy * by0_64;
        torque_mat[1][2] += fy * bz0_64;
        torque_mat[2][0] += fz * bx0_64;
        torque_mat[2][1] += fz * by0_64;
        torque_mat[2][2] += fz * bz0_64;
    }

    OverlapGrad {
        overlap,
        force,
        torque_mat,
    }
}

/// Computes ROCS pharmacophore ("color") Gaussian overlap and analytical rigid-body gradient.
pub fn color_overlap_and_grad(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
    cff: &ColorForceField,
) -> OverlapGrad {
    let na = ref_conf.num_colors;
    let nb = fit_conf.num_colors;
    if na == 0 || nb == 0 {
        return OverlapGrad::default();
    }

    let r00 = rot[0][0] as f32;
    let r01 = rot[0][1] as f32;
    let r02 = rot[0][2] as f32;
    let r10 = rot[1][0] as f32;
    let r11 = rot[1][1] as f32;
    let r12 = rot[1][2] as f32;
    let r20 = rot[2][0] as f32;
    let r21 = rot[2][1] as f32;
    let r22 = rot[2][2] as f32;
    let tx = trans[0] as f32;
    let ty = trans[1] as f32;
    let tz = trans[2] as f32;

    let mut overlap = 0.0f64;
    let mut force = [0.0f64; 3];
    let mut torque_mat = [[0.0f64; 3]; 3];

    for j in 0..nb {
        let tj = match ColorType::from_u8(fit_conf.color_type[j]) {
            Some(t) => t,
            None => continue,
        };
        let bx0 = fit_conf.color_x[j];
        let by0 = fit_conf.color_y[j];
        let bz0 = fit_conf.color_z[j];
        let bj = fit_conf.color_alpha[j];
        let wj = fit_conf.color_weight[j] * cff.weights[tj as usize];

        let bx = r00 * bx0 + r01 * by0 + r02 * bz0 + tx;
        let by = r10 * bx0 + r11 * by0 + r12 * bz0 + ty;
        let bz = r20 * bx0 + r21 * by0 + r22 * bz0 + tz;

        let mut ov_j = 0.0f32;
        let mut fx = 0.0f32;
        let mut fy = 0.0f32;
        let mut fz = 0.0f32;

        for i in 0..na {
            let ti = match ColorType::from_u8(ref_conf.color_type[i]) {
                Some(t) => t,
                None => continue,
            };
            let m = cff.interaction(ti, tj);
            if m == 0.0 {
                continue;
            }
            let dx = bx - ref_conf.color_x[i];
            let dy = by - ref_conf.color_y[i];
            let dz = bz - ref_conf.color_z[i];
            let d2 = dx * dx + dy * dy + dz * dz;

            let bi = ref_conf.color_alpha[i];
            let delta = (bi * bj) / (bi + bj);
            let arg = -delta * d2;
            if arg > -20.0 {
                let wi = ref_conf.color_weight[i] * cff.weights[ti as usize];
                let cij = m * wi * wj * fast_exp_neg_f32(arg);
                ov_j += cij;
                let coeff = -2.0 * delta * cij;
                fx += coeff * dx;
                fy += coeff * dy;
                fz += coeff * dz;
            }
        }

        let fx64 = fx as f64;
        let fy64 = fy as f64;
        let fz64 = fz as f64;
        let bx0_64 = bx0 as f64;
        let by0_64 = by0 as f64;
        let bz0_64 = bz0 as f64;

        overlap += ov_j as f64;
        force[0] += fx64;
        force[1] += fy64;
        force[2] += fz64;

        torque_mat[0][0] += fx64 * bx0_64;
        torque_mat[0][1] += fx64 * by0_64;
        torque_mat[0][2] += fx64 * bz0_64;
        torque_mat[1][0] += fy64 * bx0_64;
        torque_mat[1][1] += fy64 * by0_64;
        torque_mat[1][2] += fy64 * bz0_64;
        torque_mat[2][0] += fz64 * bx0_64;
        torque_mat[2][1] += fz64 * by0_64;
        torque_mat[2][2] += fz64 * bz0_64;
    }

    OverlapGrad {
        overlap,
        force,
        torque_mat,
    }
}

/// Fast overlap-only evaluation for color features (used when scoring after shape-only optimization).
pub fn color_overlap_only(
    ref_conf: &ConformerView<'_>,
    fit_conf: &ConformerView<'_>,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
    cff: &ColorForceField,
) -> f64 {
    color_overlap_and_grad(ref_conf, fit_conf, rot, trans, cff).overlap
}

/// Computes smooth analytical Gaussian steric clash between a rigidly transformed fit conformer
/// and receptor pocket exclusion spheres in the query's canonical frame.
pub fn exclusion_overlap_and_grad(
    excl: &CanonicalExclusion,
    fit_conf: &ConformerView<'_>,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
) -> OverlapGrad {
    let ne = excl.x.len();
    let nb = fit_conf.num_atoms;
    if ne == 0 || nb == 0 {
        return OverlapGrad::default();
    }

    let r00 = rot[0][0] as f32;
    let r01 = rot[0][1] as f32;
    let r02 = rot[0][2] as f32;
    let r10 = rot[1][0] as f32;
    let r11 = rot[1][1] as f32;
    let r12 = rot[1][2] as f32;
    let r20 = rot[2][0] as f32;
    let r21 = rot[2][1] as f32;
    let r22 = rot[2][2] as f32;
    let tx = trans[0] as f32;
    let ty = trans[1] as f32;
    let tz = trans[2] as f32;

    let mut overlap = 0.0f64;
    let mut force = [0.0f64; 3];
    let mut torque_mat = [[0.0f64; 3]; 3];

    for j in 0..nb {
        let bx0 = fit_conf.atom_x[j];
        let by0 = fit_conf.atom_y[j];
        let bz0 = fit_conf.atom_z[j];
        let aj = fit_conf.atom_alpha[j];

        let bx = r00 * bx0 + r01 * by0 + r02 * bz0 + tx;
        let by = r10 * bx0 + r11 * by0 + r12 * bz0 + ty;
        let bz = r20 * bx0 + r21 * by0 + r22 * bz0 + tz;

        let mut ov_j = 0.0f32;
        let mut fx = 0.0f32;
        let mut fy = 0.0f32;
        let mut fz = 0.0f32;

        for e in 0..ne {
            let dx = bx - excl.x[e];
            let dy = by - excl.y[e];
            let dz = bz - excl.z[e];
            let d2 = dx * dx + dy * dy + dz * dz;
            // Fast spatial cutoff: receptor clashes vanish beyond ~5 Å
            if d2 > 25.0 {
                continue;
            }
            let ae = excl.alpha[e];
            let delta = (ae * aj) / (ae + aj);
            let arg = -delta * d2;
            if arg > -20.0 {
                let eij = excl.weight[e] * fast_exp_neg_f32(arg);
                ov_j += eij;
                let coeff = -2.0 * delta * eij;
                fx += coeff * dx;
                fy += coeff * dy;
                fz += coeff * dz;
            }
        }

        let fx64 = fx as f64;
        let fy64 = fy as f64;
        let fz64 = fz as f64;
        let bx0_64 = bx0 as f64;
        let by0_64 = by0 as f64;
        let bz0_64 = bz0 as f64;

        overlap += ov_j as f64;
        force[0] += fx64;
        force[1] += fy64;
        force[2] += fz64;

        torque_mat[0][0] += fx64 * bx0_64;
        torque_mat[0][1] += fx64 * by0_64;
        torque_mat[0][2] += fx64 * bz0_64;
        torque_mat[1][0] += fy64 * bx0_64;
        torque_mat[1][1] += fy64 * by0_64;
        torque_mat[1][2] += fy64 * bz0_64;
        torque_mat[2][0] += fz64 * bx0_64;
        torque_mat[2][1] += fz64 * by0_64;
        torque_mat[2][2] += fz64 * bz0_64;
    }

    OverlapGrad {
        overlap,
        force,
        torque_mat,
    }
}
