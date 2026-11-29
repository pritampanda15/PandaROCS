// PandaROCS GPU Compute Shader (WGSL — Apple Metal / Vulkan / DX12)
// Exact Grant & Pickup (1996) Gaussian Shape + Mills-Dean Pharmacophore Overlap &
// Analytical SO(3) Lie-Algebra Rigid-Body Optimization (1 conformer per GPU thread).

struct GpuAtom {
    x: f32,
    y: f32,
    z: f32,
    alpha: f32,
    amp: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct GpuColor {
    x: f32,
    y: f32,
    z: f32,
    alpha: f32,
    weight: f32,
    ctype: u32,
    _pad0: u32,
    _pad1: u32,
};

struct ConformerHeader {
    atom_offset: u32,
    num_atoms: u32,
    color_offset: u32,
    num_colors: u32,
    self_shape: f32,
    self_color: f32,
    _pad0: u32,
    _pad1: u32,
};

struct QueryParams {
    num_atoms: u32,
    num_colors: u32,
    num_conformers: u32,
    opt_mode: u32,       // 0 = Shape, 1 = Combo
    refine_starts: u32,  // 1 = Fast-Screen (4 coarse + top-1 refine), 2 = Top-2, 4 = All-4
    max_iters: u32,
    self_shape: f32,
    self_color: f32,
    color_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct GpuResult {
    shape_overlap: f32,
    color_overlap: f32,
    shape_tanimoto: f32,
    color_tanimoto: f32,
    tanimoto_combo: f32,
    qw: f32,
    qx: f32,
    qy: f32,
    qz: f32,
    tx: f32,
    ty: f32,
    tz: f32,
};

@group(0) @binding(0) var<uniform> params: QueryParams;
@group(0) @binding(1) var<storage, read> q_atoms: array<GpuAtom>;
@group(0) @binding(2) var<storage, read> q_colors: array<GpuColor>;
@group(0) @binding(3) var<storage, read> headers: array<ConformerHeader>;
@group(0) @binding(4) var<storage, read> f_atoms: array<GpuAtom>;
@group(0) @binding(5) var<storage, read> f_colors: array<GpuColor>;
@group(0) @binding(6) var<storage, read_write> results: array<GpuResult>;

const PI: f32 = 3.14159265359;

fn q_norm(q: vec4<f32>) -> vec4<f32> {
    let n = length(q);
    if (n > 1e-8) {
        return q / n;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 0.0);
}

// Quaternion product (w, x, y, z)
fn q_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

fn q_to_mat(q: vec4<f32>) -> mat3x3<f32> {
    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    // Column-major mat3x3 in WGSL
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy))
    );
}

struct EvalOut {
    obj: f32,
    shape: f32,
    color: f32,
    gt: vec3<f32>,
    tau: vec3<f32>,
};

fn eval_pose(
    hdr: ConformerHeader,
    q: vec4<f32>,
    t: vec3<f32>,
    need_grad: bool
) -> EvalOut {
    let rot = q_to_mat(q);
    var shape_ov: f32 = 0.0;
    var color_ov: f32 = 0.0;
    var gt = vec3<f32>(0.0, 0.0, 0.0);
    var tau = vec3<f32>(0.0, 0.0, 0.0);

    let qa_n = params.num_atoms;
    let fa_off = hdr.atom_offset;
    let fa_n = hdr.num_atoms;

    for (var j: u32 = 0u; j < fa_n; j = j + 1u) {
        let fb = f_atoms[fa_off + j];
        let rb = rot * vec3<f32>(fb.x, fb.y, fb.z);
        let p = rb + t;
        var f_atom = vec3<f32>(0.0, 0.0, 0.0);

        for (var i: u32 = 0u; i < qa_n; i = i + 1u) {
            let qa = q_atoms[i];
            let d = p - vec3<f32>(qa.x, qa.y, qa.z);
            let d2 = dot(d, d);
            let a_sum = qa.alpha + fb.alpha;
            let inv_sum = 1.0 / a_sum;
            let gamma = qa.alpha * fb.alpha * inv_sum;
            let arg = -gamma * d2;
            if (arg > -18.0) {
                let pi_s = PI * inv_sum;
                let pref = qa.amp * fb.amp * pi_s * sqrt(pi_s);
                let v = pref * exp(arg);
                shape_ov = shape_ov + v;
                if (need_grad) {
                    f_atom = f_atom + (-2.0 * gamma * v) * d;
                }
            }
        }
        if (need_grad) {
            gt = gt + f_atom;
            tau = tau + cross(rb, f_atom);
        }
    }

    let qc_n = params.num_colors;
    let fc_off = hdr.color_offset;
    let fc_n = hdr.num_colors;
    let use_color_grad = need_grad && (params.opt_mode == 1u);
    let cscale = params.color_scale;

    if (qc_n > 0u && fc_n > 0u) {
        for (var j: u32 = 0u; j < fc_n; j = j + 1u) {
            let fc = f_colors[fc_off + j];
            let rb = rot * vec3<f32>(fc.x, fc.y, fc.z);
            let p = rb + t;
            var f_col = vec3<f32>(0.0, 0.0, 0.0);

            for (var i: u32 = 0u; i < qc_n; i = i + 1u) {
                let qc = q_colors[i];
                if (qc.ctype == fc.ctype) {
                    let d = p - vec3<f32>(qc.x, qc.y, qc.z);
                    let d2 = dot(d, d);
                    let gamma = (qc.alpha * fc.alpha) / (qc.alpha + fc.alpha);
                    let arg = -gamma * d2;
                    if (arg > -18.0) {
                        let v = qc.weight * fc.weight * exp(arg);
                        color_ov = color_ov + v;
                        if (use_color_grad) {
                            f_col = f_col + (-2.0 * gamma * v * cscale) * d;
                        }
                    }
                }
            }
            if (use_color_grad) {
                gt = gt + f_col;
                tau = tau + cross(rb, f_col);
            }
        }
    }

    var obj = shape_ov;
    if (params.opt_mode == 1u) {
        obj = shape_ov + cscale * color_ov;
    }

    var out: EvalOut;
    out.obj = obj;
    out.shape = shape_ov;
    out.color = color_ov;
    out.gt = gt;
    out.tau = tau;
    return out;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.num_conformers) {
        return;
    }

    let hdr = headers[idx];
    var starts: array<vec4<f32>, 4>;
    starts[0] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    starts[1] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    starts[2] = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    starts[3] = vec4<f32>(0.0, 0.0, 0.0, 1.0);

    // Phase 1: Coarse evaluation of all 4 canonical inertial starts
    var coarse_scores: array<f32, 4>;
    var order: array<u32, 4> = array<u32, 4>(0u, 1u, 2u, 3u);
    for (var s: u32 = 0u; s < 4u; s = s + 1u) {
        let ev = eval_pose(hdr, starts[s], vec3<f32>(0.0, 0.0, 0.0), false);
        coarse_scores[s] = ev.obj;
    }

    // Insertion sort 4 starts descending by coarse objective
    for (var i: u32 = 1u; i < 4u; i = i + 1u) {
        let key_idx = order[i];
        let key_val = coarse_scores[key_idx];
        var j = i;
        while (j > 0u && coarse_scores[order[j - 1u]] < key_val) {
            order[j] = order[j - 1u];
            j = j - 1u;
        }
        order[j] = key_idx;
    }

    let n_ref = min(4u, max(1u, params.refine_starts));
    var best_obj: f32 = -1e30;
    var best_shape: f32 = 0.0;
    var best_color: f32 = 0.0;
    var best_q = starts[order[0]];
    var best_t = vec3<f32>(0.0, 0.0, 0.0);

    // Phase 2: Analytical SO(3) Lie-Algebra Gradient Ascent with Backtracking Line Search
    for (var k: u32 = 0u; k < n_ref; k = k + 1u) {
        var q = starts[order[k]];
        var t = vec3<f32>(0.0, 0.0, 0.0);
        var cur = eval_pose(hdr, q, t, true);
        var step_t: f32 = 0.025;
        var step_r: f32 = 0.015;

        for (var it: u32 = 0u; it < params.max_iters; it = it + 1u) {
            let g_norm = length(cur.gt) + length(cur.tau);
            if (g_norm < 1e-3) {
                break;
            }
            // Normalized bounded step with backtracking guarantee
            let inv_gt = 1.0 / max(1.0, length(cur.gt));
            let inv_tau = 1.0 / max(1.0, length(cur.tau));
            let dir_t = cur.gt * inv_gt;
            let dir_r = cur.tau * inv_tau;

            var accepted = false;
            var alpha = 1.0;
            for (var ls: u32 = 0u; ls < 5u; ls = ls + 1u) {
                let dt = dir_t * (step_t * alpha * 14.0);
                let dr = dir_r * (step_r * alpha * 14.0);
                let dq = q_norm(vec4<f32>(1.0, 0.5 * dr.x, 0.5 * dr.y, 0.5 * dr.z));
                let q_try = q_norm(q_mul(dq, q));
                let t_try = t + dt;
                let cand = eval_pose(hdr, q_try, t_try, false);
                if (cand.obj > cur.obj + 1e-5) {
                    q = q_try;
                    t = t_try;
                    cur = eval_pose(hdr, q, t, true);
                    step_t = min(0.06, step_t * 1.18);
                    step_r = min(0.04, step_r * 1.18);
                    accepted = true;
                    break;
                }
                alpha = alpha * 0.4;
            }
            if (!accepted) {
                step_t = step_t * 0.45;
                step_r = step_r * 0.45;
                if (step_t < 1e-4) {
                    break;
                }
            }
        }

        if (cur.obj > best_obj) {
            best_obj = cur.obj;
            best_shape = cur.shape;
            best_color = cur.color;
            best_q = q;
            best_t = t;
        }
    }

    let denom_s = params.self_shape + hdr.self_shape - best_shape;
    let st = clamp(best_shape / max(denom_s, 1e-8), 0.0, 1.0);
    var ct: f32 = 0.0;
    let denom_c = params.self_color + hdr.self_color - best_color;
    if (denom_c > 1e-8) {
        ct = clamp(best_color / denom_c, 0.0, 1.0);
    }

    var res: GpuResult;
    res.shape_overlap = best_shape;
    res.color_overlap = best_color;
    res.shape_tanimoto = st;
    res.color_tanimoto = ct;
    res.tanimoto_combo = st + ct;
    res.qw = best_q.x;
    res.qx = best_q.y;
    res.qy = best_q.z;
    res.qz = best_q.w;
    res.tx = best_t.x;
    res.ty = best_t.y;
    res.tz = best_t.z;
    results[idx] = res;
}
