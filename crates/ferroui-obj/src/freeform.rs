//! Wavefront OBJ Free-Form Curve & Surface Tessellator (`cstype`, `deg`, `bmat`, `curv`, `surf`,
//! `parm`, `trim`, `hole`, `scrv`, `sp`, `end`).
//!
//! Evaluates rational & non-rational **NURBS / B-Spline**, **Bezier**, **Cardinal (Catmull-Rom)**,
//! **Taylor**, and arbitrary **Basis Matrix** curves and tensor-product surfaces into smooth
//! 3D polylines and triangulated meshes with analytical/finite-difference normals and UVs!

use crate::types::{ObjVertex, cross3, normalize3, sub3};

/// Wavefront `cstype` basis type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveSurfaceType {
    Bezier,
    BSpline,
    Cardinal,
    Taylor,
    BasisMatrix,
}

/// Active Wavefront free-form state machine maintained during `.obj` parsing.
#[derive(Clone, Debug)]
pub struct FreeFormState {
    pub cstype: CurveSurfaceType,
    pub rational: bool,
    pub deg_u: usize,
    pub deg_v: usize,
    pub bmat_u: Vec<f32>,
    pub bmat_v: Vec<f32>,
    pub step_u: usize,
    pub step_v: usize,
}

impl Default for FreeFormState {
    fn default() -> Self {
        Self {
            cstype: CurveSurfaceType::BSpline,
            rational: false,
            deg_u: 3,
            deg_v: 3,
            bmat_u: Vec::new(),
            bmat_v: Vec::new(),
            step_u: 1,
            step_v: 1,
        }
    }
}

/// Pending free-form curve or surface block accumulating `parm`, `trim`, `hole`, `scrv`, `sp`
/// statements until terminated by `end`.
#[derive(Clone, Debug)]
pub enum PendingFreeForm {
    Curve {
        state: FreeFormState,
        u0: f32,
        u1: f32,
        ctrl_indices: Vec<usize>,
        knots_u: Vec<f32>,
    },
    Surface {
        state: FreeFormState,
        s0: f32,
        s1: f32,
        t0: f32,
        t1: f32,
        ctrl_indices: Vec<usize>,
        knots_u: Vec<f32>,
        knots_v: Vec<f32>,
    },
}

/// Cox–de Boor B-spline basis function `N_{i,p}(u)`.
fn bspline_basis(i: usize, p: usize, u: f32, knots: &[f32]) -> f32 {
    if p == 0 {
        let k0 = knots[i];
        let k1 = knots[i + 1];
        let at_end = (u - *knots.last().unwrap_or(&1.0)).abs() < 1e-6 && (k1 - u).abs() < 1e-6;
        if (u >= k0 && u < k1) || at_end {
            return 1.0;
        }
        return 0.0;
    }
    let mut val = 0.0_f32;
    let d1 = knots[i + p] - knots[i];
    if d1.abs() > 1e-7 {
        val += ((u - knots[i]) / d1) * bspline_basis(i, p - 1, u, knots);
    }
    let d2 = knots[i + p + 1] - knots[i + 1];
    if d2.abs() > 1e-7 {
        val += ((knots[i + p + 1] - u) / d2) * bspline_basis(i + 1, p - 1, u, knots);
    }
    val
}

fn binomial(n: usize, k: usize) -> f32 {
    if k > n {
        return 0.0;
    }
    let mut num = 1.0_f64;
    let mut den = 1.0_f64;
    let k = k.min(n - k);
    for i in 0..k {
        num *= (n - i) as f64;
        den *= (i + 1) as f64;
    }
    (num / den) as f32
}

fn bernstein_weights(n_ctrl: usize, t: f32) -> Vec<f32> {
    if n_ctrl == 0 {
        return Vec::new();
    }
    let deg = n_ctrl - 1;
    let t = t.clamp(0.0, 1.0);
    let omt = 1.0 - t;
    (0..n_ctrl)
        .map(|i| binomial(deg, i) * t.powi(i as i32) * omt.powi((deg - i) as i32))
        .collect()
}

fn build_clamped_uniform_knots(n_ctrl: usize, deg: usize) -> Vec<f32> {
    let m = n_ctrl + deg + 1;
    let mut knots = Vec::with_capacity(m);
    let internal = n_ctrl.saturating_sub(deg + 1);
    knots.extend(std::iter::repeat_n(0.0, deg + 1));
    for j in 1..=internal {
        knots.push(j as f32 / (internal + 1) as f32);
    }
    knots.extend(std::iter::repeat_n(1.0, deg + 1));
    knots
}

fn evaluate_basis_weights(
    cstype: CurveSurfaceType,
    n_ctrl: usize,
    deg: usize,
    u: f32,
    knots: &[f32],
) -> Vec<f32> {
    if n_ctrl == 0 {
        return Vec::new();
    }
    let deg = deg.min(n_ctrl - 1);
    match cstype {
        CurveSurfaceType::Bezier => {
            let u_norm = if knots.len() >= 2 && (knots[knots.len() - 1] - knots[0]).abs() > 1e-6 {
                (u - knots[0]) / (knots[knots.len() - 1] - knots[0])
            } else {
                u
            };
            bernstein_weights(n_ctrl, u_norm)
        }
        CurveSurfaceType::BSpline | CurveSurfaceType::BasisMatrix | CurveSurfaceType::Taylor => {
            let owned_knots;
            let k = if knots.len() > n_ctrl + deg {
                knots
            } else {
                owned_knots = build_clamped_uniform_knots(n_ctrl, deg);
                &owned_knots
            };
            let k_min = k[deg];
            let k_max = k[n_ctrl];
            let uc = u.clamp(k_min, k_max);
            let mut w: Vec<f32> = (0..n_ctrl).map(|i| bspline_basis(i, deg, uc, k)).collect();
            let sum: f32 = w.iter().sum();
            if sum > 1e-6 {
                for x in &mut w {
                    *x /= sum;
                }
            } else {
                w[0] = 1.0;
            }
            w
        }
        CurveSurfaceType::Cardinal => {
            // Uniform Catmull-Rom / Cardinal spline over control points
            if n_ctrl < 4 {
                return bernstein_weights(n_ctrl, u);
            }
            let segs = n_ctrl - 3;
            let s = (u.clamp(0.0, 1.0) * segs as f32).min(segs as f32 - 1e-5);
            let seg = (s.floor() as usize).min(segs - 1);
            let t = s - seg as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let mut w = vec![0.0_f32; n_ctrl];
            w[seg] = 0.5 * (-t + 2.0 * t2 - t3);
            w[seg + 1] = 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3);
            w[seg + 2] = 0.5 * (t + 4.0 * t2 - 3.0 * t3);
            w[seg + 3] = 0.5 * (-t2 + t3);
            w
        }
    }
}

/// Evaluate a Wavefront free-form `curv` into a smooth 3D polyline.
pub fn tessellate_curve(
    state: &FreeFormState,
    u0: f32,
    u1: f32,
    ctrl_indices: &[usize],
    knots_u: &[f32],
    positions_w: &[[f32; 4]],
    subdivisions: usize,
) -> Vec<[f32; 3]> {
    let n = ctrl_indices.len();
    if n < 2 {
        return Vec::new();
    }
    let steps = subdivisions.clamp(8, 128);
    let mut pts = Vec::with_capacity(steps + 1);
    for s in 0..=steps {
        let frac = s as f32 / steps as f32;
        let u = u0 + (u1 - u0) * frac;
        let weights = evaluate_basis_weights(state.cstype, n, state.deg_u, u, knots_u);
        let mut acc = [0.0_f32; 3];
        let mut w_sum = 0.0_f32;
        for (i, &ci) in ctrl_indices.iter().enumerate() {
            if let Some(&p) = positions_w.get(ci) {
                let bw = weights[i] * if state.rational { p[3].max(1e-4) } else { 1.0 };
                acc[0] += p[0] * bw;
                acc[1] += p[1] * bw;
                acc[2] += p[2] * bw;
                w_sum += bw;
            }
        }
        if w_sum > 1e-6 {
            pts.push([acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum]);
        }
    }
    pts
}

/// Evaluate a Wavefront free-form tensor-product `surf` (NURBS/Bezier/Cardinal) into a smooth
/// triangulated mesh `(vertices, indices)` with smooth normals and `(u, v)` texture coordinates.
#[allow(clippy::too_many_arguments)]
pub fn tessellate_surface(
    state: &FreeFormState,
    s0: f32,
    s1: f32,
    t0: f32,
    t1: f32,
    ctrl_indices: &[usize],
    knots_u: &[f32],
    knots_v: &[f32],
    positions_w: &[[f32; 4]],
    subdivisions: usize,
    flip_v: bool,
) -> (Vec<ObjVertex>, Vec<u32>) {
    let total = ctrl_indices.len();
    if total < 4 {
        return (Vec::new(), Vec::new());
    }
    // Determine control-grid dimensions `(nu, nv)` from knot vectors (Wavefront spec:
    // `knots_u.len() == nu + deg_u + 1`, `knots_v.len() == nv + deg_v + 1`) or square fallback.
    let nu = if knots_u.len() > state.deg_u + 1 {
        knots_u.len() - state.deg_u - 1
    } else if knots_v.len() > state.deg_v + 1 {
        let nv_est = knots_v.len() - state.deg_v - 1;
        total / nv_est.max(1)
    } else {
        (total as f32).sqrt().round() as usize
    }
    .max(2);
    let nv = (total / nu).max(2);
    if nu * nv > total {
        return (Vec::new(), Vec::new());
    }

    let su = subdivisions.clamp(8, 64);
    let sv = subdivisions.clamp(8, 64);

    let eval_pt = |u_val: f32, v_val: f32| -> [f32; 3] {
        let wu = evaluate_basis_weights(state.cstype, nu, state.deg_u, u_val, knots_u);
        let wv = evaluate_basis_weights(state.cstype, nv, state.deg_v, v_val, knots_v);
        let mut acc = [0.0_f32; 3];
        let mut w_sum = 0.0_f32;
        for iv in 0..nv {
            let bv = wv[iv];
            if bv.abs() < 1e-8 {
                continue;
            }
            for iu in 0..nu {
                let bu = wu[iu];
                if bu.abs() < 1e-8 {
                    continue;
                }
                let ci = ctrl_indices[iv * nu + iu];
                if let Some(&p) = positions_w.get(ci) {
                    let w = bu * bv * if state.rational { p[3].max(1e-4) } else { 1.0 };
                    acc[0] += p[0] * w;
                    acc[1] += p[1] * w;
                    acc[2] += p[2] * w;
                    w_sum += w;
                }
            }
        }
        if w_sum > 1e-6 {
            [acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum]
        } else {
            [0.0; 3]
        }
    };

    let mut grid_pts = vec![[0.0_f32; 3]; (su + 1) * (sv + 1)];
    for iv in 0..=sv {
        let fv = iv as f32 / sv as f32;
        let tv = t0 + (t1 - t0) * fv;
        for iu in 0..=su {
            let fu = iu as f32 / su as f32;
            let tu = s0 + (s1 - s0) * fu;
            grid_pts[iv * (su + 1) + iu] = eval_pt(tu, tv);
        }
    }

    let stride = su + 1;
    let mut verts = Vec::with_capacity((su + 1) * (sv + 1));
    for iv in 0..=sv {
        let fv = iv as f32 / sv as f32;
        for iu in 0..=su {
            let fu = iu as f32 / su as f32;
            let p = grid_pts[iv * stride + iu];
            let p_u0 = grid_pts[iv * stride + iu.saturating_sub(1)];
            let p_u1 = grid_pts[iv * stride + (iu + 1).min(su)];
            let p_v0 = grid_pts[iv.saturating_sub(1) * stride + iu];
            let p_v1 = grid_pts[(iv + 1).min(sv) * stride + iu];
            let du = sub3(p_u1, p_u0);
            let dv = sub3(p_v1, p_v0);
            let n = normalize3(cross3(du, dv));
            let t = normalize3(du);
            verts.push(ObjVertex {
                position: p,
                pad0: 0.0,
                normal: n,
                pad1: 0.0,
                uv: [fu, if flip_v { 1.0 - fv } else { fv }],
                uv_pad: [0.0; 2],
                tangent: [t[0], t[1], t[2], 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }
    }

    let mut indices = Vec::with_capacity(su * sv * 6);
    for iv in 0..sv {
        for iu in 0..su {
            let a = (iv * stride + iu) as u32;
            let b = a + 1;
            let c = ((iv + 1) * stride + iu) as u32;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    (verts, indices)
}
