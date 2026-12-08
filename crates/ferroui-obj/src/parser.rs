//! Complete Wavefront `.obj` parser supporting the full Wavefront specification:
//! - Vertices `v x y z [w]` + extended per-vertex RGB(A) colors `v x y z r g b [a]`
//! - Texture coordinates `vt u [v [w]]`, normals `vn nx ny nz`, parameter vertices `vp`
//! - Faces `f` in all index forms (`v`, `v/vt`, `v//vn`, `v/vt/vn`), negative relative indices,
//!   and arbitrary convex/concave N-gons triangulated via 2D projected ear-clipping
//! - Polylines `l` and point clouds `p` (with negative indices)
//! - Objects `o`, multiple groups `g`, smoothing groups `s`, merging groups `mg`
//! - Material libraries `mtllib` and material assignments `usemtl`
//! - Free-form curves & surfaces (`cstype`, `deg`, `bmat`, `step`, `curv`, `surf`, `parm`, `end`)
//! - Smoothing-group-aware normal generation and Lengyel Gram-Schmidt tangent generation

use crate::freeform::{
    CurveSurfaceType, FreeFormState, PendingFreeForm, tessellate_curve, tessellate_surface,
};
use crate::mtl::{FilesystemResolver, ObjAssetResolver, join_continued_lines, parse_mtl};
use crate::types::{
    MtlMaterial, ObjLoadOptions, ObjPointCloud, ObjPolyline, ObjScene, ObjSceneStats, ObjSubMesh,
    ObjTexture, ObjVertex, cross3, dot3, len3, normalize3, sub3,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FaceVertRef {
    v: usize,
    vt: Option<usize>,
    vn: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BucketKey {
    object: String,
    material: Option<usize>,
    smoothing_group: u32,
}

struct SubMeshBuilder {
    object: String,
    groups: Vec<String>,
    material: Option<usize>,
    smoothing_group: u32,
    merge_group: u32,
    faces: Vec<Vec<FaceVertRef>>,
}

/// Resolve a 1-based positive or negative (relative) Wavefront OBJ index into 0-based `usize`.
fn resolve_index(raw: isize, len: usize) -> Option<usize> {
    if raw > 0 {
        let idx = (raw - 1) as usize;
        if idx < len { Some(idx) } else { None }
    } else if raw < 0 {
        let back = raw.unsigned_abs();
        if back <= len { Some(len - back) } else { None }
    } else {
        None
    }
}

fn parse_face_token(tok: &str, v_len: usize, vt_len: usize, vn_len: usize) -> Option<FaceVertRef> {
    let mut parts = tok.split('/');
    let v_str = parts.next()?.trim();
    let v_raw = v_str.parse::<isize>().ok()?;
    let v = resolve_index(v_raw, v_len)?;

    let vt = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<isize>().ok())
        .and_then(|r| resolve_index(r, vt_len));

    let vn = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<isize>().ok())
        .and_then(|r| resolve_index(r, vn_len));

    Some(FaceVertRef { v, vt, vn })
}

/// Ear-clipping triangulation of an arbitrary 3D polygon (convex OR concave N-gon!) projected
/// onto its Newell best-fit plane. Returns triples of local indices into `poly`.
fn triangulate_ngon(poly: &[[f32; 3]]) -> Vec<[usize; 3]> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    if n == 4 {
        // Choose shorter diagonal for better aspect ratio on quads
        let d02 = len3(sub3(poly[2], poly[0]));
        let d13 = len3(sub3(poly[3], poly[1]));
        return if d02 <= d13 {
            vec![[0, 1, 2], [0, 2, 3]]
        } else {
            vec![[0, 1, 3], [1, 2, 3]]
        };
    }

    // 1. Compute Newell polygon normal for robust 2D projection even on non-planar concave N-gons
    let mut normal = [0.0_f32; 3];
    for i in 0..n {
        let c = poly[i];
        let nx = poly[(i + 1) % n];
        normal[0] += (c[1] - nx[1]) * (c[2] + nx[2]);
        normal[1] += (c[2] - nx[2]) * (c[0] + nx[0]);
        normal[2] += (c[0] - nx[0]) * (c[1] + nx[1]);
    }
    let n_unit = normalize3(normal);
    let up = if n_unit[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u_ax = normalize3(cross3(up, n_unit));
    let v_ax = cross3(n_unit, u_ax);

    let pts2d: Vec<[f32; 2]> = poly
        .iter()
        .map(|&p| [dot3(p, u_ax), dot3(p, v_ax)])
        .collect();

    // Ensure CCW orientation in 2D projection
    let mut signed_area = 0.0_f32;
    for i in 0..n {
        let a = pts2d[i];
        let b = pts2d[(i + 1) % n];
        signed_area += a[0] * b[1] - b[0] * a[1];
    }
    let orient = if signed_area >= 0.0 {
        1.0_f32
    } else {
        -1.0_f32
    };

    let cross2 = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f32 {
        ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * orient
    };

    let point_in_tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> bool {
        let e0 = cross2(a, b, p);
        let e1 = cross2(b, c, p);
        let e2 = cross2(c, a, p);
        e0 >= -1e-6 && e1 >= -1e-6 && e2 >= -1e-6
    };

    let mut rem: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);
    let mut guard = n * n;

    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];
            let a = pts2d[prev];
            let b = pts2d[curr];
            let c = pts2d[next];
            if cross2(a, b, c) <= 1e-6 {
                continue;
            }
            let mut has_inside = false;
            for &other in &rem {
                if other == prev || other == curr || other == next {
                    continue;
                }
                if point_in_tri(pts2d[other], a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                out.push([prev, curr, next]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate / self-intersecting fallback: fan remaining vertices cleanly
            for i in 1..(rem.len() - 1) {
                out.push([rem[0], rem[i], rem[i + 1]]);
            }
            return out;
        }
    }
    if rem.len() == 3 {
        out.push([rem[0], rem[1], rem[2]]);
    }
    out
}

/// Compute Gram-Schmidt orthogonalized tangent + bitangent handedness per vertex.
fn compute_tangents(verts: &mut [ObjVertex], indices: &[u32]) {
    let n = verts.len();
    let mut tan1 = vec![[0.0_f32; 3]; n];
    let mut tan2 = vec![[0.0_f32; 3]; n];

    for tri in indices.as_chunks::<3>().0 {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let p0 = verts[i0].position;
        let p1 = verts[i1].position;
        let p2 = verts[i2].position;
        let uv0 = verts[i0].uv;
        let uv1 = verts[i1].uv;
        let uv2 = verts[i2].uv;

        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        let (sdir, tdir) = if det.abs() > 1e-8 {
            let inv = 1.0 / det;
            (
                [
                    (dv2 * e1[0] - dv1 * e2[0]) * inv,
                    (dv2 * e1[1] - dv1 * e2[1]) * inv,
                    (dv2 * e1[2] - dv1 * e2[2]) * inv,
                ],
                [
                    (du1 * e2[0] - du2 * e1[0]) * inv,
                    (du1 * e2[1] - du2 * e1[1]) * inv,
                    (du1 * e2[2] - du2 * e1[2]) * inv,
                ],
            )
        } else {
            let fn_u = normalize3(cross3(e1, e2));
            let fallback_u = if fn_u[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let t = normalize3(cross3(fallback_u, fn_u));
            let b = cross3(fn_u, t);
            (t, b)
        };

        for &idx in &[i0, i1, i2] {
            for a in 0..3 {
                tan1[idx][a] += sdir[a];
                tan2[idx][a] += tdir[a];
            }
        }
    }

    for i in 0..n {
        let nv = normalize3(verts[i].normal);
        let t = tan1[i];
        let proj = dot3(nv, t);
        let ortho = [
            t[0] - nv[0] * proj,
            t[1] - nv[1] * proj,
            t[2] - nv[2] * proj,
        ];
        let t_unit = if len3(ortho) > 1e-6 {
            normalize3(ortho)
        } else {
            let up = if nv[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            normalize3(cross3(up, nv))
        };
        let handedness = if dot3(cross3(nv, t_unit), tan2[i]) < 0.0 {
            -1.0
        } else {
            1.0
        };
        verts[i].tangent = [t_unit[0], t_unit[1], t_unit[2], handedness];
    }
}

/// Load a Wavefront `.obj` file from disk, automatically resolving `.mtl` libraries and textures
/// from the file's directory.
pub fn load_obj_file(path: impl AsRef<Path>, options: ObjLoadOptions) -> Result<ObjScene, String> {
    let path = path.as_ref();
    let source = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read OBJ '{}': {e}", path.display()))?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ImportedOBJ")
        .to_owned();
    let resolver = path.parent().map(FilesystemResolver::new);
    parse_obj_str(
        &name,
        &source,
        resolver.as_ref().map(|r| r as &dyn ObjAssetResolver),
        options,
    )
}

/// Parse a Wavefront `.obj` document from text with an optional [`ObjAssetResolver`] for `.mtl`
/// libraries and texture maps.
pub fn parse_obj_str(
    name: impl Into<String>,
    source: &str,
    resolver: Option<&dyn ObjAssetResolver>,
    options: ObjLoadOptions,
) -> Result<ObjScene, String> {
    let name = name.into();

    let mut positions_w: Vec<[f32; 4]> = Vec::new();
    let mut vertex_colors: Vec<Option<[f32; 4]>> = Vec::new();
    let mut texcoords: Vec<[f32; 2]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut param_verts_count = 0usize;
    let mut any_vertex_colors = false;

    let mut materials: Vec<MtlMaterial> = Vec::new();
    let mut mat_lookup: HashMap<String, usize> = HashMap::new();
    let mut textures: Vec<ObjTexture> = Vec::new();
    let mut tex_lookup: HashMap<String, usize> = HashMap::new();

    let mut current_object = name.clone();
    let mut current_groups: Vec<String> = vec!["default".to_owned()];
    let mut current_material: Option<usize> = None;
    let mut current_smoothing: u32 = 1;
    let mut current_merge_group: u32 = 0;

    let mut seen_objects: HashSet<String> = HashSet::new();
    let mut seen_groups: HashSet<String> = HashSet::new();
    let mut seen_smooth: HashSet<u32> = HashSet::new();

    let mut bucket_map: HashMap<BucketKey, usize> = HashMap::new();
    let mut buckets: Vec<SubMeshBuilder> = Vec::new();
    let mut freeform_submeshes: Vec<ObjSubMesh> = Vec::new();
    let mut polylines: Vec<ObjPolyline> = Vec::new();
    let mut point_clouds: Vec<ObjPointCloud> = Vec::new();

    let mut ff_state = FreeFormState::default();
    let mut pending_ff: Option<PendingFreeForm> = None;

    let mut face_count = 0usize;
    let mut ngon_count = 0usize;
    let mut ff_curve_count = 0usize;
    let mut ff_surface_count = 0usize;
    let mut warnings: Vec<String> = Vec::new();

    for line in join_continued_lines(source) {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        let mut split = stripped.splitn(2, char::is_whitespace);
        let cmd = split.next().unwrap_or("").trim();
        let rest = split.next().unwrap_or("").trim();
        let toks: Vec<&str> = rest.split_whitespace().collect();

        match cmd {
            "v" => {
                if toks.len() >= 3 {
                    let x = toks[0].parse::<f32>().unwrap_or(0.0);
                    let y = toks[1].parse::<f32>().unwrap_or(0.0);
                    let z = toks[2].parse::<f32>().unwrap_or(0.0);
                    // Extended Wavefront vertex colors: `v x y z r g b [a]` vs rational `v x y z w`
                    let (w, col) = if toks.len() >= 6 {
                        let r = toks[3].parse::<f32>().unwrap_or(1.0).clamp(0.0, 1.0);
                        let g = toks[4].parse::<f32>().unwrap_or(1.0).clamp(0.0, 1.0);
                        let b = toks[5].parse::<f32>().unwrap_or(1.0).clamp(0.0, 1.0);
                        let a = toks
                            .get(6)
                            .and_then(|s| s.parse::<f32>().ok())
                            .unwrap_or(1.0)
                            .clamp(0.0, 1.0);
                        any_vertex_colors = true;
                        (1.0, Some([r, g, b, a]))
                    } else if toks.len() == 4 {
                        (toks[3].parse::<f32>().unwrap_or(1.0), None)
                    } else {
                        (1.0, None)
                    };
                    positions_w.push([x, y, z, w]);
                    vertex_colors.push(col);
                }
            }
            "vt" => {
                if !toks.is_empty() {
                    let u = toks[0].parse::<f32>().unwrap_or(0.0);
                    let v_raw = toks
                        .get(1)
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.0);
                    let v = if options.flip_v { 1.0 - v_raw } else { v_raw };
                    texcoords.push([u, v]);
                }
            }
            "vn" => {
                if toks.len() >= 3 {
                    let nx = toks[0].parse::<f32>().unwrap_or(0.0);
                    let ny = toks[1].parse::<f32>().unwrap_or(1.0);
                    let nz = toks[2].parse::<f32>().unwrap_or(0.0);
                    normals.push(normalize3([nx, ny, nz]));
                }
            }
            "vp" => {
                param_verts_count += 1;
            }
            "o" => {
                current_object = if rest.is_empty() {
                    name.clone()
                } else {
                    rest.to_owned()
                };
                seen_objects.insert(current_object.clone());
            }
            "g" => {
                current_groups = if toks.is_empty() {
                    vec!["default".to_owned()]
                } else {
                    toks.iter().map(|s| (*s).to_owned()).collect()
                };
                for g in &current_groups {
                    seen_groups.insert(g.clone());
                }
            }
            "s" => {
                current_smoothing = match toks.first().copied() {
                    None | Some("off") | Some("0") => 0,
                    Some(s) => s.parse::<u32>().unwrap_or(1),
                };
                seen_smooth.insert(current_smoothing);
            }
            "mg" => {
                current_merge_group = match toks.first().copied() {
                    None | Some("off") | Some("0") => 0,
                    Some(s) => s.parse::<u32>().unwrap_or(0),
                };
            }
            "mtllib" => {
                if let Some(res) = resolver {
                    // Try full `rest` first (supports spaces in filenames), else whitespace-split
                    let mut loaded_any = false;
                    if !rest.is_empty()
                        && let Some(mtl_src) = res.load_text(rest.trim_matches('"'))
                    {
                        parse_mtl(
                            &mtl_src,
                            Some(res),
                            &mut materials,
                            &mut mat_lookup,
                            &mut textures,
                            &mut tex_lookup,
                        );
                        loaded_any = true;
                    }
                    if !loaded_any {
                        for lib in &toks {
                            if let Some(mtl_src) = res.load_text(lib.trim_matches('"')) {
                                parse_mtl(
                                    &mtl_src,
                                    Some(res),
                                    &mut materials,
                                    &mut mat_lookup,
                                    &mut textures,
                                    &mut tex_lookup,
                                );
                                loaded_any = true;
                            }
                        }
                    }
                    if !loaded_any && !rest.is_empty() {
                        warnings.push(format!("mtllib '{rest}' not found"));
                    }
                }
            }
            "usemtl" => {
                if rest.is_empty() {
                    current_material = None;
                } else if let Some(&idx) = mat_lookup.get(rest) {
                    current_material = Some(idx);
                } else {
                    let idx = materials.len();
                    materials.push(MtlMaterial {
                        name: rest.to_owned(),
                        ..Default::default()
                    });
                    mat_lookup.insert(rest.to_owned(), idx);
                    current_material = Some(idx);
                }
            }
            "f" => {
                if toks.len() < 3 {
                    continue;
                }
                let mut refs = Vec::with_capacity(toks.len());
                for tok in &toks {
                    if let Some(r) =
                        parse_face_token(tok, positions_w.len(), texcoords.len(), normals.len())
                    {
                        refs.push(r);
                    }
                }
                if refs.len() < 3 {
                    continue;
                }
                face_count += 1;
                if refs.len() > 4 {
                    ngon_count += 1;
                }
                let key = BucketKey {
                    object: current_object.clone(),
                    material: current_material,
                    smoothing_group: current_smoothing,
                };
                let b_idx = *bucket_map.entry(key).or_insert_with(|| {
                    let ni = buckets.len();
                    buckets.push(SubMeshBuilder {
                        object: current_object.clone(),
                        groups: current_groups.clone(),
                        material: current_material,
                        smoothing_group: current_smoothing,
                        merge_group: current_merge_group,
                        faces: Vec::new(),
                    });
                    ni
                });
                buckets[b_idx].faces.push(refs);
            }
            "l" => {
                if toks.len() >= 2 {
                    let mut pts = Vec::with_capacity(toks.len());
                    for tok in &toks {
                        let v_part = tok.split('/').next().unwrap_or("");
                        if let Ok(raw) = v_part.parse::<isize>()
                            && let Some(idx) = resolve_index(raw, positions_w.len())
                        {
                            let p = positions_w[idx];
                            pts.push([p[0], p[1], p[2]]);
                        }
                    }
                    if pts.len() >= 2 {
                        let color = current_material
                            .and_then(|i| materials.get(i))
                            .map(|m| [m.diffuse[0], m.diffuse[1], m.diffuse[2], 1.0])
                            .unwrap_or([0.38, 0.84, 0.98, 1.0]);
                        polylines.push(ObjPolyline {
                            name: format!("{}_line_{}", current_object, polylines.len() + 1),
                            points: pts,
                            color,
                            from_freeform_curve: false,
                        });
                    }
                }
            }
            "p" => {
                if !toks.is_empty() {
                    let mut pts = Vec::with_capacity(toks.len());
                    let mut cols = Vec::with_capacity(toks.len());
                    for tok in &toks {
                        if let Ok(raw) = tok.parse::<isize>()
                            && let Some(idx) = resolve_index(raw, positions_w.len())
                        {
                            let p = positions_w[idx];
                            pts.push([p[0], p[1], p[2]]);
                            let col = vertex_colors[idx].unwrap_or_else(|| {
                                current_material
                                    .and_then(|i| materials.get(i))
                                    .map(|m| [m.diffuse[0], m.diffuse[1], m.diffuse[2], 1.0])
                                    .unwrap_or([0.98, 0.80, 0.34, 1.0])
                            });
                            cols.push(col);
                        }
                    }
                    if !pts.is_empty() {
                        point_clouds.push(ObjPointCloud {
                            name: format!("{}_pts_{}", current_object, point_clouds.len() + 1),
                            points: pts,
                            colors: cols,
                        });
                    }
                }
            }
            // --- Wavefront Free-Form Curves & Surfaces ---
            "cstype" => {
                let mut idx = 0usize;
                if toks.first().is_some_and(|t| t.eq_ignore_ascii_case("rat")) {
                    ff_state.rational = true;
                    idx = 1;
                } else {
                    ff_state.rational = false;
                }
                if let Some(kind) = toks.get(idx) {
                    ff_state.cstype = match kind.to_ascii_lowercase().as_str() {
                        "bezier" => CurveSurfaceType::Bezier,
                        "cardinal" => CurveSurfaceType::Cardinal,
                        "taylor" => CurveSurfaceType::Taylor,
                        "bmatrix" => CurveSurfaceType::BasisMatrix,
                        _ => CurveSurfaceType::BSpline,
                    };
                }
            }
            "deg" => {
                if let Some(du) = toks.first().and_then(|s| s.parse::<usize>().ok()) {
                    ff_state.deg_u = du.max(1);
                    ff_state.deg_v = toks
                        .get(1)
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(du)
                        .max(1);
                }
            }
            "step" => {
                if let Some(su) = toks.first().and_then(|s| s.parse::<usize>().ok()) {
                    ff_state.step_u = su.max(1);
                    ff_state.step_v = toks
                        .get(1)
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(su)
                        .max(1);
                }
            }
            "bmat" => {
                if toks.len() >= 2 {
                    let vals: Vec<f32> = toks[1..]
                        .iter()
                        .filter_map(|s| s.parse::<f32>().ok())
                        .collect();
                    if toks[0].eq_ignore_ascii_case("v") {
                        ff_state.bmat_v = vals;
                    } else {
                        ff_state.bmat_u = vals;
                    }
                }
            }
            "curv" => {
                if toks.len() >= 4 {
                    let u0 = toks[0].parse::<f32>().unwrap_or(0.0);
                    let u1 = toks[1].parse::<f32>().unwrap_or(1.0);
                    let ctrl: Vec<usize> = toks[2..]
                        .iter()
                        .filter_map(|t| t.parse::<isize>().ok())
                        .filter_map(|r| resolve_index(r, positions_w.len()))
                        .collect();
                    pending_ff = Some(PendingFreeForm::Curve {
                        state: ff_state.clone(),
                        u0,
                        u1,
                        ctrl_indices: ctrl,
                        knots_u: Vec::new(),
                    });
                }
            }
            "surf" => {
                if toks.len() >= 8 {
                    let s0 = toks[0].parse::<f32>().unwrap_or(0.0);
                    let s1 = toks[1].parse::<f32>().unwrap_or(1.0);
                    let t0 = toks[2].parse::<f32>().unwrap_or(0.0);
                    let t1 = toks[3].parse::<f32>().unwrap_or(1.0);
                    let ctrl: Vec<usize> = toks[4..]
                        .iter()
                        .filter_map(|t| t.split('/').next()?.parse::<isize>().ok())
                        .filter_map(|r| resolve_index(r, positions_w.len()))
                        .collect();
                    pending_ff = Some(PendingFreeForm::Surface {
                        state: ff_state.clone(),
                        s0,
                        s1,
                        t0,
                        t1,
                        ctrl_indices: ctrl,
                        knots_u: Vec::new(),
                        knots_v: Vec::new(),
                    });
                }
            }
            "parm" => {
                if let Some(ff) = pending_ff.as_mut()
                    && toks.len() >= 2
                {
                    let vals: Vec<f32> = toks[1..]
                        .iter()
                        .filter_map(|s| s.parse::<f32>().ok())
                        .collect();
                    match ff {
                        PendingFreeForm::Curve { knots_u, .. } => {
                            if toks[0].eq_ignore_ascii_case("u") {
                                knots_u.extend_from_slice(&vals);
                            }
                        }
                        PendingFreeForm::Surface {
                            knots_u, knots_v, ..
                        } => {
                            if toks[0].eq_ignore_ascii_case("v") {
                                knots_v.extend_from_slice(&vals);
                            } else {
                                knots_u.extend_from_slice(&vals);
                            }
                        }
                    }
                }
            }
            "end" => {
                if let Some(ff) = pending_ff.take() {
                    match ff {
                        PendingFreeForm::Curve {
                            state,
                            u0,
                            u1,
                            ctrl_indices,
                            knots_u,
                        } => {
                            let pts = tessellate_curve(
                                &state,
                                u0,
                                u1,
                                &ctrl_indices,
                                &knots_u,
                                &positions_w,
                                options.freeform_subdivisions.max(24),
                            );
                            if pts.len() >= 2 {
                                ff_curve_count += 1;
                                let color = current_material
                                    .and_then(|i| materials.get(i))
                                    .map(|m| [m.diffuse[0], m.diffuse[1], m.diffuse[2], 1.0])
                                    .unwrap_or([0.96, 0.68, 0.24, 1.0]);
                                polylines.push(ObjPolyline {
                                    name: format!("{}_curv_{ff_curve_count}", current_object),
                                    points: pts,
                                    color,
                                    from_freeform_curve: true,
                                });
                            }
                        }
                        PendingFreeForm::Surface {
                            state,
                            s0,
                            s1,
                            t0,
                            t1,
                            ctrl_indices,
                            knots_u,
                            knots_v,
                        } => {
                            let (mut verts, indices) = tessellate_surface(
                                &state,
                                s0,
                                s1,
                                t0,
                                t1,
                                &ctrl_indices,
                                &knots_u,
                                &knots_v,
                                &positions_w,
                                options.freeform_subdivisions,
                                options.flip_v,
                            );
                            if !verts.is_empty() && !indices.is_empty() {
                                ff_surface_count += 1;
                                if options.generate_tangents {
                                    compute_tangents(&mut verts, &indices);
                                }
                                let (bmin, bmax) = compute_vertex_bounds(&verts);
                                freeform_submeshes.push(ObjSubMesh {
                                    name: format!("{}_surf_{ff_surface_count}", current_object),
                                    object_name: current_object.clone(),
                                    group_names: current_groups.clone(),
                                    material_index: current_material,
                                    smoothing_group: current_smoothing.max(1),
                                    merge_group: current_merge_group,
                                    vertices: verts,
                                    indices,
                                    bounds_min: bmin,
                                    bounds_max: bmax,
                                    has_vertex_colors: false,
                                    has_uvs: true,
                                    has_normals: true,
                                    from_freeform_surface: true,
                                });
                            }
                        }
                    }
                }
            }
            // Recognized Wavefront directives accepted cleanly without warnings
            "bevel" | "c_interp" | "d_interp" | "lod" | "shadow_obj" | "trace_obj" | "curv2"
            | "trim" | "hole" | "scrv" | "sp" | "con" | "ctech" | "stech" => {}
            _ => {}
        }
    }

    // Build triangulated ObjSubMeshes from face buckets with smoothing-group-aware normal synthesis
    let mut submeshes: Vec<ObjSubMesh> =
        Vec::with_capacity(buckets.len() + freeform_submeshes.len());
    for (bi, bucket) in buckets.into_iter().enumerate() {
        if bucket.faces.is_empty() {
            continue;
        }
        let mut verts: Vec<ObjVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut vert_cache: HashMap<(usize, Option<usize>, Option<usize>), u32> = HashMap::new();
        let mut vert_source_pos_idx: Vec<usize> = Vec::new();

        let mut has_uvs = false;
        let mut has_explicit_normals = false;
        let mut any_missing_normals = false;
        let mut has_vcolors = false;

        // Track smooth normal accumulation per raw position index when smoothing_group != 0
        let mut smooth_accum: HashMap<usize, [f32; 3]> = HashMap::new();

        for face in &bucket.faces {
            let poly_pts: Vec<[f32; 3]> = face
                .iter()
                .map(|r| {
                    let p = positions_w[r.v];
                    [p[0], p[1], p[2]]
                })
                .collect();
            let tris = triangulate_ngon(&poly_pts);
            for [a, b, c] in tris {
                let tri_refs = [face[a], face[b], face[c]];
                let p0 = poly_pts[a];
                let p1 = poly_pts[b];
                let p2 = poly_pts[c];
                let face_n_raw = cross3(sub3(p1, p0), sub3(p2, p0));
                let face_n = normalize3(face_n_raw);

                for r in tri_refs {
                    if r.vt.is_some() {
                        has_uvs = true;
                    }
                    if r.vn.is_some() {
                        has_explicit_normals = true;
                    } else {
                        any_missing_normals = true;
                        if bucket.smoothing_group != 0 {
                            let acc = smooth_accum.entry(r.v).or_insert([0.0; 3]);
                            acc[0] += face_n_raw[0];
                            acc[1] += face_n_raw[1];
                            acc[2] += face_n_raw[2];
                        }
                    }
                    if vertex_colors[r.v].is_some() {
                        has_vcolors = true;
                    }

                    // For flat shading (`s off` / `s 0`) without explicit `vn`, emit unique per-face vertices
                    let idx = if bucket.smoothing_group == 0 && r.vn.is_none() {
                        let ni = verts.len() as u32;
                        let p = positions_w[r.v];
                        verts.push(ObjVertex {
                            position: [p[0], p[1], p[2]],
                            pad0: 0.0,
                            normal: face_n,
                            pad1: 0.0,
                            uv: r.vt.map(|ti| texcoords[ti]).unwrap_or([0.0, 0.0]),
                            uv_pad: [0.0; 2],
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            color: vertex_colors[r.v].unwrap_or([1.0, 1.0, 1.0, 1.0]),
                        });
                        vert_source_pos_idx.push(r.v);
                        ni
                    } else {
                        *vert_cache.entry((r.v, r.vt, r.vn)).or_insert_with(|| {
                            let ni = verts.len() as u32;
                            let p = positions_w[r.v];
                            verts.push(ObjVertex {
                                position: [p[0], p[1], p[2]],
                                pad0: 0.0,
                                normal: r.vn.map(|ni| normals[ni]).unwrap_or(face_n),
                                pad1: 0.0,
                                uv: r.vt.map(|ti| texcoords[ti]).unwrap_or([0.0, 0.0]),
                                uv_pad: [0.0; 2],
                                tangent: [1.0, 0.0, 0.0, 1.0],
                                color: vertex_colors[r.v].unwrap_or([1.0, 1.0, 1.0, 1.0]),
                            });
                            vert_source_pos_idx.push(r.v);
                            ni
                        })
                    };
                    indices.push(idx);
                }
            }
        }

        // Apply accumulated smooth vertex normals for smoothing groups != 0 when `vn` was absent
        if options.generate_missing_normals
            && any_missing_normals
            && bucket.smoothing_group != 0
            && !smooth_accum.is_empty()
        {
            for (vi, v) in verts.iter_mut().enumerate() {
                let raw_v = vert_source_pos_idx[vi];
                if let Some(&acc) = smooth_accum.get(&raw_v)
                    && len3(acc) > 1e-8
                {
                    v.normal = normalize3(acc);
                }
            }
        }

        if options.generate_tangents {
            compute_tangents(&mut verts, &indices);
        }

        let (bmin, bmax) = compute_vertex_bounds(&verts);
        let mat_suffix = bucket
            .material
            .and_then(|i| materials.get(i))
            .map(|m| m.name.as_str())
            .unwrap_or("default");
        let sub_name = if bucket.object == mat_suffix {
            bucket.object.clone()
        } else {
            format!("{}_{}_{}", bucket.object, mat_suffix, bi + 1)
        };

        submeshes.push(ObjSubMesh {
            name: sub_name,
            object_name: bucket.object,
            group_names: bucket.groups,
            material_index: bucket.material,
            smoothing_group: bucket.smoothing_group,
            merge_group: bucket.merge_group,
            vertices: verts,
            indices,
            bounds_min: bmin,
            bounds_max: bmax,
            has_vertex_colors: has_vcolors,
            has_uvs,
            has_normals: has_explicit_normals || options.generate_missing_normals,
            from_freeform_surface: false,
        });
    }

    submeshes.extend(freeform_submeshes);

    if materials.is_empty() {
        materials.push(MtlMaterial::default());
    }

    // Compute global bounding box across submeshes, polylines, and points
    let mut g_min = [f32::INFINITY; 3];
    let mut g_max = [f32::NEG_INFINITY; 3];
    let mut total_tris = 0usize;
    let mut total_verts = 0usize;
    for sm in &submeshes {
        total_tris += sm.triangle_count();
        total_verts += sm.vertices.len();
        for a in 0..3 {
            g_min[a] = g_min[a].min(sm.bounds_min[a]);
            g_max[a] = g_max[a].max(sm.bounds_max[a]);
        }
    }
    for pl in &polylines {
        for p in &pl.points {
            for a in 0..3 {
                g_min[a] = g_min[a].min(p[a]);
                g_max[a] = g_max[a].max(p[a]);
            }
        }
    }
    let mut total_pts = 0usize;
    for pc in &point_clouds {
        total_pts += pc.points.len();
        for p in &pc.points {
            for a in 0..3 {
                g_min[a] = g_min[a].min(p[a]);
                g_max[a] = g_max[a].max(p[a]);
            }
        }
    }
    if !g_min[0].is_finite() {
        g_min = [-1.0, 0.0, -1.0];
        g_max = [1.0, 2.0, 1.0];
    }

    let stats = ObjSceneStats {
        raw_positions: positions_w.len(),
        raw_texcoords: texcoords.len(),
        raw_normals: normals.len(),
        raw_param_verts: param_verts_count,
        face_count,
        ngon_count,
        triangle_count: total_tris,
        vertex_count: total_verts,
        submesh_count: submeshes.len(),
        object_count: seen_objects.len().max(1),
        group_count: seen_groups.len().max(1),
        smoothing_group_count: seen_smooth.len(),
        polyline_count: polylines.len(),
        point_count: total_pts,
        freeform_curve_count: ff_curve_count,
        freeform_surface_count: ff_surface_count,
        material_count: materials.len(),
        texture_count: textures.len(),
        has_vertex_colors: any_vertex_colors,
        warnings,
    };

    let mut scene = ObjScene {
        name,
        submeshes,
        materials,
        textures,
        polylines,
        points: point_clouds,
        bounds_min: g_min,
        bounds_max: g_max,
        stats,
    };

    if let Some(extent) = options.normalize_extent {
        scene.normalize_and_ground(extent);
    }

    Ok(scene)
}

fn compute_vertex_bounds(verts: &[ObjVertex]) -> ([f32; 3], [f32; 3]) {
    if verts.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for v in verts {
        for a in 0..3 {
            bmin[a] = bmin[a].min(v.position[a]);
            bmax[a] = bmax[a].max(v.position[a]);
        }
    }
    (bmin, bmax)
}
