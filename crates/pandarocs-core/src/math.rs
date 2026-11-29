//! Rigid-body 3D math: unit quaternions, analytical rotation derivatives,
//! right-handed 3x3 symmetric eigensolver, and inertial frame canonicalization.

use serde::{Deserialize, Serialize};

/// A 3D rigid-body transformation: `x' = R(quat) * x + trans`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RigidTransform {
    /// Unit quaternion `[w, x, y, z]`.
    pub quat: [f32; 4],
    /// Translation vector `[tx, ty, tz]`.
    pub trans: [f32; 3],
}

impl Default for RigidTransform {
    fn default() -> Self {
        Self::identity()
    }
}

impl RigidTransform {
    #[inline]
    pub const fn identity() -> Self {
        Self {
            quat: [1.0, 0.0, 0.0, 0.0],
            trans: [0.0, 0.0, 0.0],
        }
    }

    /// Converts the unit quaternion into a row-major 3x3 rotation matrix.
    #[inline]
    pub fn rotation_matrix(&self) -> [[f32; 3]; 3] {
        quat_to_mat3(quat_normalize(self.quat))
    }

    /// Applies the transform to a 3D point: `R * p + t`.
    #[inline]
    pub fn apply(&self, p: [f32; 3]) -> [f32; 3] {
        let r = self.rotation_matrix();
        [
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + self.trans[0],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + self.trans[1],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + self.trans[2],
        ]
    }

    /// Returns the inverse rigid transformation: `x = R^T * (x' - t)`.
    #[inline]
    pub fn inverse(&self) -> Self {
        let q = quat_normalize(self.quat);
        let q_inv = quat_conjugate(q);
        let r_inv = quat_to_mat3(q_inv);
        let t = self.trans;
        let t_inv = [
            -(r_inv[0][0] * t[0] + r_inv[0][1] * t[1] + r_inv[0][2] * t[2]),
            -(r_inv[1][0] * t[0] + r_inv[1][1] * t[1] + r_inv[1][2] * t[2]),
            -(r_inv[2][0] * t[0] + r_inv[2][1] * t[1] + r_inv[2][2] * t[2]),
        ];
        Self {
            quat: q_inv,
            trans: t_inv,
        }
    }

    /// Composes two transforms: `self(other(x))`.
    #[inline]
    pub fn compose(&self, other: &Self) -> Self {
        let q1 = quat_normalize(self.quat);
        let q2 = quat_normalize(other.quat);
        let q = quat_normalize(quat_mul(q1, q2));
        let r1 = quat_to_mat3(q1);
        let t2 = other.trans;
        let t = [
            r1[0][0] * t2[0] + r1[0][1] * t2[1] + r1[0][2] * t2[2] + self.trans[0],
            r1[1][0] * t2[0] + r1[1][1] * t2[1] + r1[1][2] * t2[2] + self.trans[1],
            r1[2][0] * t2[0] + r1[2][1] * t2[1] + r1[2][2] * t2[2] + self.trans[2],
        ];
        Self { quat: q, trans: t }
    }
}

/// Normalizes a quaternion `[w, x, y, z]`. Falls back to identity if degenerate.
#[inline]
pub fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 < 1e-24 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / n2.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline]
pub fn quat_normalize_f64(q: [f64; 4]) -> ([f64; 4], f64) {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 < 1e-30 {
        return ([1.0, 0.0, 0.0, 0.0], 1.0);
    }
    let norm = n2.sqrt();
    let inv = 1.0 / norm;
    ([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv], norm)
}

#[inline]
pub fn quat_conjugate(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
pub fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Converts a unit quaternion `[w, x, y, z]` to a row-major 3x3 rotation matrix.
#[inline]
pub fn quat_to_mat3(q: [f32; 4]) -> [[f32; 3]; 3] {
    let [w, x, y, z] = q;
    let ww = w * w;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
    ]
}

#[inline]
pub fn quat_to_mat3_f64(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    let ww = w * w;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    [
        [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
    ]
}

/// Given the 3x3 force-position outer product `G[r][c] = sum_j (df/db_j[r]) * b0_j[c]`
/// and an unnormalized quaternion `q`, computes `df/dq` via the exact analytical chain rule
/// through `q_hat = q / ||q||` and the homogeneous rotation matrix `R(q_hat)`.
#[inline]
pub fn grad_quat_from_force_matrix(g: &[[f64; 3]; 3], q: [f64; 4]) -> [f64; 4] {
    let ([w, x, y, z], norm) = quat_normalize_f64(q);

    // df/dq_hat_k = tr(G^T * dR/dq_hat_k) = sum_{r,c} G[r][c] * (dR/dq_hat_k)[r][c]
    let df_dw = 2.0
        * (g[0][0] * w - g[0][1] * z + g[0][2] * y + g[1][0] * z + g[1][1] * w
            - g[1][2] * x
            - g[2][0] * y
            + g[2][1] * x
            + g[2][2] * w);

    let df_dx = 2.0
        * (g[0][0] * x + g[0][1] * y + g[0][2] * z + g[1][0] * y - g[1][1] * x - g[1][2] * w
            + g[2][0] * z
            + g[2][1] * w
            - g[2][2] * x);

    let df_dy = 2.0
        * (-g[0][0] * y + g[0][1] * x + g[0][2] * w + g[1][0] * x + g[1][1] * y + g[1][2] * z
            - g[2][0] * w
            + g[2][1] * z
            - g[2][2] * y);

    let df_dz = 2.0
        * (-g[0][0] * z - g[0][1] * w + g[0][2] * x + g[1][0] * w - g[1][1] * z
            + g[1][2] * y
            + g[2][0] * x
            + g[2][1] * y
            + g[2][2] * z);

    // Project onto tangent plane of unit sphere: df/dq = (1/||q||) * (I - q_hat q_hat^T) df/dq_hat
    let dot = df_dw * w + df_dx * x + df_dy * y + df_dz * z;
    let inv_norm = 1.0 / norm;
    [
        (df_dw - dot * w) * inv_norm,
        (df_dx - dot * x) * inv_norm,
        (df_dy - dot * y) * inv_norm,
        (df_dz - dot * z) * inv_norm,
    ]
}

/// Converts a proper orthonormal 3x3 rotation matrix (det = +1) to a unit quaternion `[w, x, y, z]`.
pub fn mat3_to_quat(r: [[f64; 3]; 3]) -> [f32; 4] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let (w, x, y, z) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        (
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        )
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        (
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        )
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        (
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        )
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        (
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        )
    };
    quat_normalize([w as f32, x as f32, y as f32, z as f32])
}

/// Jacobi eigensolver for a 3x3 real symmetric matrix.
/// Returns `(eigenvalues, eigenvectors_as_columns)` sorted in descending eigenvalue order,
/// guaranteed to form a right-handed orthonormal basis (`det(V) = +1`).
pub fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..50 {
        // Find largest off-diagonal element
        let mut p = 0;
        let mut q = 1;
        let mut max_val = a[0][1].abs();
        if a[0][2].abs() > max_val {
            p = 0;
            q = 2;
            max_val = a[0][2].abs();
        }
        if a[1][2].abs() > max_val {
            p = 1;
            q = 2;
            max_val = a[1][2].abs();
        }
        if max_val < 1e-13 {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        // Rotate A
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        #[allow(clippy::needless_range_loop)]
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                let new_rp = c * arp - s * arq;
                let new_rq = s * arp + c * arq;
                a[r][p] = new_rp;
                a[p][r] = new_rp;
                a[r][q] = new_rq;
                a[q][r] = new_rq;
            }
        }

        // Accumulate eigenvectors
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let mut evals = [a[0][0], a[1][1], a[2][2]];
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| evals[j].total_cmp(&evals[i]));

    let sorted_evals = [evals[order[0]], evals[order[1]], evals[order[2]]];
    let mut cols = [[0.0f64; 3]; 3];
    for c in 0..3 {
        let src = order[c];
        #[allow(clippy::needless_range_loop)]
        for r in 0..3 {
            cols[r][c] = v[r][src];
        }
    }

    // Enforce right-handed coordinate frame (det = +1)
    let det = cols[0][0] * (cols[1][1] * cols[2][2] - cols[1][2] * cols[2][1])
        - cols[0][1] * (cols[1][0] * cols[2][2] - cols[1][2] * cols[2][0])
        + cols[0][2] * (cols[1][0] * cols[2][1] - cols[1][1] * cols[2][0]);
    if det < 0.0 {
        for row in &mut cols {
            row[2] = -row[2];
        }
    }

    evals = sorted_evals;
    (evals, cols)
}

/// Computes the canonical inertial frame (centroid at origin, principal axes aligned to X, Y, Z)
/// for a set of 3D coordinates with optional positive weights.
///
/// Returns `(orig_to_canonical, principal_moments)` where `orig_to_canonical.apply(p)` maps
/// original coordinates into the canonical frame.
pub fn compute_inertial_frame(coords: &[[f32; 3]], weights: &[f32]) -> (RigidTransform, [f32; 3]) {
    if coords.is_empty() {
        return (RigidTransform::identity(), [0.0; 3]);
    }
    let mut w_sum = 0.0f64;
    let mut mu = [0.0f64; 3];
    for (p, &w) in coords.iter().zip(weights.iter()) {
        let wf = (w as f64).max(1e-6);
        w_sum += wf;
        mu[0] += wf * p[0] as f64;
        mu[1] += wf * p[1] as f64;
        mu[2] += wf * p[2] as f64;
    }
    mu[0] /= w_sum;
    mu[1] /= w_sum;
    mu[2] /= w_sum;

    // 3x3 covariance matrix C = (1/W) sum w_i (x_i - mu)(x_i - mu)^T
    let mut cov = [[0.0f64; 3]; 3];
    for (p, &w) in coords.iter().zip(weights.iter()) {
        let wf = (w as f64).max(1e-6) / w_sum;
        let dx = p[0] as f64 - mu[0];
        let dy = p[1] as f64 - mu[1];
        let dz = p[2] as f64 - mu[2];
        cov[0][0] += wf * dx * dx;
        cov[0][1] += wf * dx * dy;
        cov[0][2] += wf * dx * dz;
        cov[1][1] += wf * dy * dy;
        cov[1][2] += wf * dy * dz;
        cov[2][2] += wf * dz * dz;
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];

    let (evals, v_cols) = symmetric_eigen_3x3(cov);

    // Rotation mapping original -> canonical is R = V^T (rows are eigenvectors)
    let r = [
        [v_cols[0][0], v_cols[1][0], v_cols[2][0]],
        [v_cols[0][1], v_cols[1][1], v_cols[2][1]],
        [v_cols[0][2], v_cols[1][2], v_cols[2][2]],
    ];
    let quat = mat3_to_quat(r);
    // trans = -R * mu
    let trans = [
        -(r[0][0] * mu[0] + r[0][1] * mu[1] + r[0][2] * mu[2]) as f32,
        -(r[1][0] * mu[0] + r[1][1] * mu[1] + r[1][2] * mu[2]) as f32,
        -(r[2][0] * mu[0] + r[2][1] * mu[1] + r[2][2] * mu[2]) as f32,
    ];
    let moments = [
        evals[0].max(0.0).sqrt() as f32,
        evals[1].max(0.0).sqrt() as f32,
        evals[2].max(0.0).sqrt() as f32,
    ];
    (RigidTransform { quat, trans }, moments)
}

/// The 4 canonical ROCS inertial starting quaternions (Klein four-group V4 in SO(3)):
/// identity and 180-degree rotations about the X, Y, and Z principal axes.
pub const CANONICAL_STARTS_4: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Extended 10-start quaternion set: the 4 canonical inertial starts plus 6 axis-permutation
/// 90-degree rotations for globular / near-degenerate inertia molecules.
pub const CANONICAL_STARTS_10: [[f64; 4]; 10] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    // +-90 deg around X, Y, Z
    [
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
    ],
    [
        std::f64::consts::FRAC_1_SQRT_2,
        -std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
    ],
    [
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    ],
    [
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        -std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    ],
    [
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
        std::f64::consts::FRAC_1_SQRT_2,
    ],
    [
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        0.0,
        -std::f64::consts::FRAC_1_SQRT_2,
    ],
];
