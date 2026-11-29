//! Grant & Pickup (1996) analytical Gaussian molecular representation and SIMD-padded SoA conformers.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

use crate::error::{PandaRocsError, Result};
use crate::math::{compute_inertial_frame, RigidTransform};
use crate::molecule::{ColorForceField, ColorType, Molecule};
use crate::pharmacophore::perceive_color_features;

/// Grant & Pickup (1996) default Gaussian amplitude `p = 2.7` (standard OpenEye ROCS value).
pub const GRANT_PICKUP_P: f64 = 2.7;

/// Exact Grant & Pickup decay constant `kappa = pi * (3 * p / (4 * pi))^(2/3)`
/// ensuring single-atom Gaussian volume equals hard-sphere volume `(4/3) * pi * r^3`.
#[inline]
pub fn grant_pickup_kappa(p: f64) -> f64 {
    PI * ((3.0 * p) / (4.0 * PI)).powf(2.0 / 3.0)
}

/// Radius mode for heavy-atom shape Gaussians.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RadiiMode {
    /// Per-element Bondi van der Waals radii (C=1.70, N=1.55, O=1.52, S=1.80, ...).
    Bondi,
    /// OpenEye ROCS fast uniform carbon-radius mode (all heavy atoms use r = 1.70 Å).
    UniformCarbon,
}

/// Scoring and Gaussian representation parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoringParams {
    /// Gaussian amplitude `p` (default 2.7).
    pub gaussian_p: f64,
    /// Shape heavy-atom radius mode.
    pub radii_mode: RadiiMode,
    /// Whether to include explicit hydrogens in shape overlap (ROCS default: false, heavy atoms only).
    pub include_hydrogens: bool,
    /// Tversky alpha parameter for RefTversky (default 0.95).
    pub tversky_alpha: f32,
    /// Tversky beta parameter for RefTversky (default 0.05).
    pub tversky_beta: f32,
    /// Color force field definition.
    pub color_ff: ColorForceField,
}

impl Default for ScoringParams {
    fn default() -> Self {
        Self {
            gaussian_p: GRANT_PICKUP_P,
            radii_mode: RadiiMode::Bondi,
            include_hydrogens: false,
            tversky_alpha: 0.95,
            tversky_beta: 0.05,
            color_ff: ColorForceField::implicit_mills_dean(),
        }
    }
}

/// SIMD lane padding alignment (8 f32 lanes = 32 bytes, optimal for both AVX2 and 2x NEON).
pub const SIMD_PAD: usize = 8;

#[inline]
pub const fn pad_len(n: usize) -> usize {
    (n + SIMD_PAD - 1) & !(SIMD_PAD - 1)
}

/// Pre-canonicalized, SIMD-aligned Structure-of-Arrays (SoA) conformer representation.
///
/// Coordinates are stored in the conformer's canonical principal-axis frame
/// (centroid at origin, principal axes aligned to X, Y, Z), with `orig_to_canonical`
/// preserved so any alignment can be mapped back into original 3D coordinates.
#[derive(Debug, Clone)]
pub struct ConformerRep {
    pub name: String,
    pub mol_name: String,
    /// True number of shape atoms (heavy atoms, or all atoms if `include_hydrogens`).
    pub num_atoms: usize,
    /// Padded length (multiple of 8) for branchless SIMD loops.
    pub padded_atoms: usize,
    pub atom_x: Vec<f32>,
    pub atom_y: Vec<f32>,
    pub atom_z: Vec<f32>,
    /// Gaussian exponent `alpha_i = kappa / r_i^2`.
    pub atom_alpha: Vec<f32>,
    /// Gaussian amplitude `p_i` (0.0 in padding lanes so padded elements contribute zero).
    pub atom_amp: Vec<f32>,
    /// Heavy-atom atomic numbers (padded to `padded_atoms` with 0 in padding lanes).
    pub atom_elem: Vec<u8>,

    /// True number of pharmacophore ("color") features.
    pub num_colors: usize,
    pub color_x: Vec<f32>,
    pub color_y: Vec<f32>,
    pub color_z: Vec<f32>,
    /// Color Gaussian exponent `beta_k = kappa_c / r_k^2` (using `p_c = 1.0` or `1 / (2 * r^2)`).
    pub color_alpha: Vec<f32>,
    pub color_weight: Vec<f32>,
    pub color_type: Vec<u8>,

    /// Precomputed rigid-body invariant shape self-overlap `V_AA`.
    pub self_shape_overlap: f32,
    /// Precomputed rigid-body invariant color self-overlap `C_AA`.
    pub self_color_overlap: f32,
    /// Principal standard deviations along X, Y, Z in canonical frame.
    pub principal_moments: [f32; 3],
    /// Bounding sphere radius from origin in canonical frame.
    pub bounding_radius: f32,
    /// Transform mapping original input coordinates -> canonical frame.
    pub orig_to_canonical: RigidTransform,
}

impl ConformerRep {
    /// Builds a canonicalized, SIMD-padded `ConformerRep` from a `Molecule`.
    /// If `mol.color_features` is empty, automatically perceives ROCS Implicit Mills-Dean color features.
    pub fn from_molecule(mol: &Molecule, params: &ScoringParams) -> Result<Self> {
        let p = params.gaussian_p;
        let kappa = grant_pickup_kappa(p);

        let mut raw_coords = Vec::with_capacity(mol.atoms.len());
        let mut raw_radii = Vec::with_capacity(mol.atoms.len());
        let mut raw_weights = Vec::with_capacity(mol.atoms.len());
        let mut raw_z = Vec::with_capacity(mol.atoms.len());

        for atom in &mol.atoms {
            if !params.include_hydrogens && !atom.is_heavy() {
                continue;
            }
            let r = match params.radii_mode {
                RadiiMode::Bondi => atom.radius(),
                RadiiMode::UniformCarbon => 1.70,
            };
            raw_coords.push(atom.coords);
            raw_radii.push(r);
            // Weight inertia frame by atomic volume (~ r^3) just like Grant & Pickup
            raw_weights.push(r * r * r);
            raw_z.push(atom.atomic_num);
        }

        if raw_coords.is_empty() {
            return Err(PandaRocsError::InvalidMolecule {
                name: mol.name.clone(),
                reason: "molecule contains no heavy atoms".to_string(),
            });
        }

        let (orig_to_canonical, principal_moments) =
            compute_inertial_frame(&raw_coords, &raw_weights);

        let num_atoms = raw_coords.len();
        let padded_atoms = pad_len(num_atoms);

        let mut atom_x = vec![0.0f32; padded_atoms];
        let mut atom_y = vec![0.0f32; padded_atoms];
        let mut atom_z = vec![0.0f32; padded_atoms];
        let mut atom_alpha = vec![1.0f32; padded_atoms]; // non-zero in padding to avoid 0/0
        let mut atom_amp = vec![0.0f32; padded_atoms];
        let mut atom_elem = vec![0u8; padded_atoms];

        let mut max_r2 = 0.0f32;
        for i in 0..num_atoms {
            let c = orig_to_canonical.apply(raw_coords[i]);
            atom_x[i] = c[0];
            atom_y[i] = c[1];
            atom_z[i] = c[2];
            atom_elem[i] = raw_z[i];
            let r = raw_radii[i] as f64;
            atom_alpha[i] = (kappa / (r * r)) as f32;
            atom_amp[i] = p as f32;
            let d2 = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
            if d2 > max_r2 {
                max_r2 = d2;
            }
        }

        // Color features
        let perceived;
        let feats = if mol.color_features.is_empty() {
            perceived = perceive_color_features(mol, &params.color_ff);
            &perceived[..]
        } else {
            &mol.color_features[..]
        };

        let num_colors = feats.len();
        let mut color_x = Vec::with_capacity(num_colors);
        let mut color_y = Vec::with_capacity(num_colors);
        let mut color_z = Vec::with_capacity(num_colors);
        let mut color_alpha = Vec::with_capacity(num_colors);
        let mut color_weight = Vec::with_capacity(num_colors);
        let mut color_type = Vec::with_capacity(num_colors);

        // Color Gaussian exponent beta = 1 / (r^2) so pair decay is beta_a*beta_b/(beta_a+beta_b) = 1/(r_a^2 + r_b^2)
        // which matches ROCS smooth Gaussian color kernel exp(-d^2 / (r_a^2 + r_b^2))!
        for f in feats {
            let c = orig_to_canonical.apply(f.coords);
            color_x.push(c[0]);
            color_y.push(c[1]);
            color_z.push(c[2]);
            let r = f.radius.max(0.25);
            color_alpha.push(1.0 / (r * r));
            // Store per-feature relative multiplier (1.0 by default); type weights come from ColorForceField at eval time
            // so custom vROCS weights work identically on pre-indexed .prodb databases!
            let type_w = params.color_ff.weights[f.color_type as usize];
            let rel_w = if type_w.abs() > 1e-6 {
                f.weight / type_w
            } else {
                1.0
            };
            color_weight.push(rel_w);
            color_type.push(f.color_type as u8);
        }

        let self_shape_overlap = compute_shape_self_overlap(
            &atom_x[..num_atoms],
            &atom_y[..num_atoms],
            &atom_z[..num_atoms],
            &atom_alpha[..num_atoms],
            &atom_amp[..num_atoms],
        );

        let self_color_overlap = compute_color_self_overlap(
            &color_x,
            &color_y,
            &color_z,
            &color_alpha,
            &color_weight,
            &color_type,
            &params.color_ff,
        );

        Ok(Self {
            name: mol.name.clone(),
            mol_name: mol.base_mol_name().to_string(),
            num_atoms,
            padded_atoms,
            atom_x,
            atom_y,
            atom_z,
            atom_alpha,
            atom_amp,
            atom_elem,
            num_colors,
            color_x,
            color_y,
            color_z,
            color_alpha,
            color_weight,
            color_type,
            self_shape_overlap,
            self_color_overlap,
            principal_moments,
            bounding_radius: max_r2.sqrt(),
            orig_to_canonical,
        })
    }

    /// Returns a zero-copy borrowed view (`ConformerView`) suitable for the SIMD kernels.
    #[inline]
    pub fn view(&self) -> ConformerView<'_> {
        ConformerView {
            num_atoms: self.num_atoms,
            padded_atoms: self.padded_atoms,
            atom_x: &self.atom_x,
            atom_y: &self.atom_y,
            atom_z: &self.atom_z,
            atom_alpha: &self.atom_alpha,
            atom_amp: &self.atom_amp,
            num_colors: self.num_colors,
            color_x: &self.color_x,
            color_y: &self.color_y,
            color_z: &self.color_z,
            color_alpha: &self.color_alpha,
            color_weight: &self.color_weight,
            color_type: &self.color_type,
            self_shape_overlap: self.self_shape_overlap,
            self_color_overlap: self.self_color_overlap,
        }
    }
}

/// Zero-copy borrowed SoA view of a conformer (points directly into either a `ConformerRep`
/// or an mmap'd `.prodb` binary file!).
#[derive(Debug, Clone, Copy)]
pub struct ConformerView<'a> {
    pub num_atoms: usize,
    pub padded_atoms: usize,
    pub atom_x: &'a [f32],
    pub atom_y: &'a [f32],
    pub atom_z: &'a [f32],
    pub atom_alpha: &'a [f32],
    pub atom_amp: &'a [f32],

    pub num_colors: usize,
    pub color_x: &'a [f32],
    pub color_y: &'a [f32],
    pub color_z: &'a [f32],
    pub color_alpha: &'a [f32],
    pub color_weight: &'a [f32],
    pub color_type: &'a [u8],

    pub self_shape_overlap: f32,
    pub self_color_overlap: f32,
}

/// Computes exact first-order Gaussian self-overlap `V_AA = sum_{i,j} V_ij` in f64.
pub fn compute_shape_self_overlap(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    alphas: &[f32],
    amps: &[f32],
) -> f32 {
    let n = xs.len();
    let mut sum = 0.0f64;
    for i in 0..n {
        let xi = xs[i] as f64;
        let yi = ys[i] as f64;
        let zi = zs[i] as f64;
        let ai = alphas[i] as f64;
        let pi = amps[i] as f64;
        // Diagonal term i == i
        let diag_pref = pi * pi * (PI / (2.0 * ai)).powf(1.5);
        sum += diag_pref;

        // Symmetric off-diagonal terms 2 * V_ij
        for j in (i + 1)..n {
            let dx = xi - xs[j] as f64;
            let dy = yi - ys[j] as f64;
            let dz = zi - zs[j] as f64;
            let d2 = dx * dx + dy * dy + dz * dz;
            let aj = alphas[j] as f64;
            let a_sum = ai + aj;
            let delta = (ai * aj) / a_sum;
            let arg = -delta * d2;
            if arg > -25.0 {
                let pref = pi * (amps[j] as f64) * (PI / a_sum).powf(1.5);
                sum += 2.0 * pref * arg.exp();
            }
        }
    }
    sum as f32
}

/// Computes exact color self-overlap `C_AA` in f64.
pub fn compute_color_self_overlap(
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    alphas: &[f32],
    weights: &[f32],
    types: &[u8],
    cff: &ColorForceField,
) -> f32 {
    let n = xs.len();
    let mut sum = 0.0f64;
    for i in 0..n {
        let ti = match ColorType::from_u8(types[i]) {
            Some(t) => t,
            None => continue,
        };
        let xi = xs[i] as f64;
        let yi = ys[i] as f64;
        let zi = zs[i] as f64;
        let ai = alphas[i] as f64;
        let wi = (weights[i] * cff.weights[ti as usize]) as f64;

        let m_ii = cff.interaction(ti, ti) as f64;
        if m_ii != 0.0 {
            sum += m_ii * wi * wi;
        }

        for j in (i + 1)..n {
            let tj = match ColorType::from_u8(types[j]) {
                Some(t) => t,
                None => continue,
            };
            let m_ij = cff.interaction(ti, tj) as f64;
            if m_ij == 0.0 {
                continue;
            }
            let dx = xi - xs[j] as f64;
            let dy = yi - ys[j] as f64;
            let dz = zi - zs[j] as f64;
            let d2 = dx * dx + dy * dy + dz * dz;
            let aj = alphas[j] as f64;
            let delta = (ai * aj) / (ai + aj);
            let arg = -delta * d2;
            if arg > -25.0 {
                let wj = (weights[j] * cff.weights[tj as usize]) as f64;
                sum += 2.0 * m_ij * wi * wj * arg.exp();
            }
        }
    }
    sum as f32
}

/// Exact mathematically guaranteed Cauchy-Schwarz upper bound on Tanimoto similarity
/// from precomputed self-overlaps alone (`O(1)`, zero false negatives!).
///
/// Since `O_AB = <G_A, G_B>_{L2(R^3)} <= sqrt(O_AA * O_BB)`,
/// `T(A, B) = O_AB / (O_AA + O_BB - O_AB) <= sqrt(O_AA * O_BB) / (O_AA + O_BB - sqrt(O_AA * O_BB))`.
#[inline]
pub fn cauchy_schwarz_max_tanimoto(self_a: f32, self_b: f32) -> f32 {
    if self_a <= 0.0 || self_b <= 0.0 {
        return 0.0;
    }
    let max_ab = (self_a * self_b).sqrt();
    let denom = self_a + self_b - max_ab;
    if denom <= 0.0 {
        1.0
    } else {
        (max_ab / denom).min(1.0)
    }
}
