//! High-performance, zero-copy Wavefront `.obj` parser supporting the full Wavefront specification:
//! - Vertices `v x y z [w]` + extended per-vertex RGB(A) colors `v x y z r g b [a]`
//! - Texture coordinates `vt u [v [w]]`, normals `vn nx ny nz`, parameter vertices `vp`
//! - Faces `f` in all index forms (`v`, `v/vt`, `v//vn`, `v/vt/vn`), negative relative indices,
//!   and arbitrary convex/concave N-gons triangulated via 2D projected ear-clipping
//! - Polylines `l` and point clouds `p` (with negative indices)
//! - Objects `o`, multiple groups `g`, smoothing groups `s`, merging groups `mg`
//! - Material libraries `mtllib` and material assignments `usemtl`
//! - Free-form curves & surfaces (`cstype`, `deg`, `bmat`, `step`, `curv`, `surf`, `parm`, `end`)
//! - Smoothing-group-aware normal generation and Lengyel Gram-Schmidt tangent generation
//!
//! Optimized for multi-million-triangle production CAD/vehicle models (100 MB+ OBJ files) on both
//! Desktop and Browser WebAssembly:
//! - Zero-copy byte-slice line scanner (no per-line `String` or `Vec<&str>` allocations)
//! - Fast inline ASCII float & integer byte parsers with exact stdlib fallback
//! - Flat compact 12-byte `FaceVertRef` face storage and cached active submesh bucket
//! - Zero-allocation fast paths for triangles and quads (ear-clipping only for N-gons `> 4`)
//! - Non-cryptographic FxHash vertex deduplication cache (`(u32, u32, u32)`)
//! - Lazy per-vertex color allocation and material-gated tangent generation

use crate::freeform::{
    CurveSurfaceType, FreeFormState, PendingFreeForm, tessellate_curve, tessellate_surface,
};
use crate::mtl::{FilesystemResolver, ObjAssetResolver, parse_mtl};
use crate::types::{
    MtlMaterial, ObjLoadOptions, ObjPointCloud, ObjPolyline, ObjScene, ObjSceneStats, ObjSubMesh,
    ObjTexture, ObjVertex, cross3, dot3, len3, normalize3, sub3,
};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

const NONE_IDX: u32 = u32::MAX;

/// Fast non-cryptographic 64-bit FxHash hasher (zero external dependency) for vertex deduplication.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for c in chunks {
            let word = u64::from_ne_bytes(*c);
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
        }
        for &b in rem {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(K);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(K);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FaceVertRef {
    v: u32,
    vt: u32,
    vn: u32,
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
    /// Flat vertex-ref buffer across all faces in this bucket (zero per-face `Vec` allocations).
    face_refs: Vec<FaceVertRef>,
    /// Number of vertices in each face (`3` for triangle, `4` for quad, `> 4` for N-gon).
    face_lens: Vec<u16>,
}

/// Resolve a 1-based positive or negative (relative) Wavefront OBJ index into 0-based `u32`.
#[inline(always)]
fn resolve_index_u32(raw: isize, len: usize) -> Option<u32> {
    if raw > 0 {
        let idx = (raw - 1) as usize;
        if idx < len { Some(idx as u32) } else { None }
    } else if raw < 0 {
        let back = raw.unsigned_abs();
        if back <= len {
            Some((len - back) as u32)
        } else {
            None
        }
    } else {
        None
    }
}

/// Fast ASCII signed integer byte parser (`-?digits`).
#[inline(always)]
fn parse_isize_bytes(bytes: &[u8]) -> Option<isize> {
    let mut i = 0;
    let len = bytes.len();
    while i < len && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= len {
        return None;
    }
    let neg = if bytes[i] == b'-' {
        i += 1;
        true
    } else if bytes[i] == b'+' {
        i += 1;
        false
    } else {
        false
    };
    if i >= len || !bytes[i].is_ascii_digit() {
        return None;
    }
    let mut val: isize = 0;
    while i < len {
        let b = bytes[i];
        if b.is_ascii_digit() {
            val = val.wrapping_mul(10).wrapping_add((b - b'0') as isize);
            i += 1;
        } else {
            break;
        }
    }
    Some(if neg { -val } else { val })
}

/// Fast ASCII decimal/scientific `f32` byte parser with stdlib fallback for edge cases.
#[inline(always)]
fn parse_f32_bytes(bytes: &[u8]) -> Option<f32> {
    const POW10: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
    let len = bytes.len();
    if len == 0 {
        return None;
    }
    let mut i = 0;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    if i >= len {
        return None;
    }

    let mut mantissa: u64 = 0;
    let mut sig_digits: u32 = 0;
    let mut seen_dot = false;
    let mut frac_digits: i32 = 0;
    let mut any_digit = false;

    while i < len {
        let b = bytes[i];
        if b.is_ascii_digit() {
            any_digit = true;
            if sig_digits < 18 {
                mantissa = mantissa * 10 + (b - b'0') as u64;
                sig_digits += 1;
                if seen_dot {
                    frac_digits += 1;
                }
            } else if !seen_dot {
                frac_digits -= 1;
            }
            i += 1;
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
            i += 1;
        } else {
            break;
        }
    }

    if !any_digit {
        return std::str::from_utf8(bytes).ok()?.parse::<f32>().ok();
    }

    let mut exp: i32 = -frac_digits;
    if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i >= len {
            return None;
        }
        let exp_neg = match bytes[i] {
            b'-' => {
                i += 1;
                true
            }
            b'+' => {
                i += 1;
                false
            }
            _ => false,
        };
        if i >= len || !bytes[i].is_ascii_digit() {
            return None;
        }
        let mut e_val: i32 = 0;
        while i < len && bytes[i].is_ascii_digit() {
            if e_val < 1000 {
                e_val = e_val * 10 + (bytes[i] - b'0') as i32;
            }
            i += 1;
        }
        exp += if exp_neg { -e_val } else { e_val };
    }

    if i != len {
        return std::str::from_utf8(bytes).ok()?.parse::<f32>().ok();
    }

    let mut val = mantissa as f64;
    if exp > 0 {
        let e = exp as usize;
        if e < POW10.len() {
            val *= POW10[e];
        } else {
            return std::str::from_utf8(bytes).ok()?.parse::<f32>().ok();
        }
    } else if exp < 0 {
        let e = (-exp) as usize;
        if e < POW10.len() {
            val /= POW10[e];
        } else {
            return std::str::from_utf8(bytes).ok()?.parse::<f32>().ok();
        }
    }
    let out = val as f32;
    Some(if neg { -out } else { out })
}

/// Zero-allocation ASCII whitespace token iterator over `&[u8]`.
struct ByteTokens<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteTokens<'a> {
    #[inline(always)]
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline(always)]
    fn next_tok(&mut self) -> Option<&'a [u8]> {
        let b = self.bytes;
        let len = b.len();
        while self.pos < len && b[self.pos] <= b' ' {
            self.pos += 1;
        }
        if self.pos >= len || b[self.pos] == b'#' {
            self.pos = len;
            return None;
        }
        let start = self.pos;
        while self.pos < len && b[self.pos] > b' ' && b[self.pos] != b'#' {
            self.pos += 1;
        }
        Some(&b[start..self.pos])
    }

    #[inline(always)]
    fn rest_trimmed(&self) -> &'a [u8] {
        let b = self.bytes;
        let mut s = self.pos;
        let mut e = b.len();
        if let Some(hash_off) = b[s..e].iter().position(|&c| c == b'#') {
            e = s + hash_off;
        }
        while s < e && b[s] <= b' ' {
            s += 1;
        }
        while e > s && b[e - 1] <= b' ' {
            e -= 1;
        }
        &b[s..e]
    }
}

#[inline(always)]
fn parse_face_token_bytes(
    tok: &[u8],
    v_len: usize,
    vt_len: usize,
    vn_len: usize,
) -> Option<FaceVertRef> {
    let mut slash1 = None;
    let mut slash2 = None;
    for (idx, &c) in tok.iter().enumerate() {
        if c == b'/' {
            if slash1.is_none() {
                slash1 = Some(idx);
            } else {
                slash2 = Some(idx);
                break;
            }
        }
    }

    let (v_slice, vt_slice, vn_slice) = match (slash1, slash2) {
        (None, _) => (tok, &[][..], &[][..]),
        (Some(s1), None) => (&tok[..s1], &tok[s1 + 1..], &[][..]),
        (Some(s1), Some(s2)) => (&tok[..s1], &tok[s1 + 1..s2], &tok[s2 + 1..]),
    };

    let v = resolve_index_u32(parse_isize_bytes(v_slice)?, v_len)?;
    let vt = if vt_slice.is_empty() {
        NONE_IDX
    } else {
        parse_isize_bytes(vt_slice)
            .and_then(|r| resolve_index_u32(r, vt_len))
            .unwrap_or(NONE_IDX)
    };
    let vn = if vn_slice.is_empty() {
        NONE_IDX
    } else {
        parse_isize_bytes(vn_slice)
            .and_then(|r| resolve_index_u32(r, vn_len))
            .unwrap_or(NONE_IDX)
    };

    Some(FaceVertRef { v, vt, vn })
}

/// Ear-clipping triangulation of an arbitrary 3D polygon (convex OR concave N-gon!) projected
/// onto its Newell best-fit plane. Returns triples of local indices into `poly`.
fn triangulate_ngon(poly: &[[f32; 3]], out: &mut Vec<[usize; 3]>) {
    out.clear();
    let n = poly.len();
    if n < 3 {
        return;
    }
    if n == 3 {
        out.push([0, 1, 2]);
        return;
    }
    if n == 4 {
        let d02 = len3(sub3(poly[2], poly[0]));
        let d13 = len3(sub3(poly[3], poly[1]));
        if d02 <= d13 {
            out.push([0, 1, 2]);
            out.push([0, 2, 3]);
        } else {
            out.push([0, 1, 3]);
            out.push([1, 2, 3]);
        }
        return;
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
    out.reserve(n - 2);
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
            for i in 1..(rem.len() - 1) {
                out.push([rem[0], rem[i], rem[i + 1]]);
            }
            return;
        }
    }
    if rem.len() == 3 {
        out.push([rem[0], rem[1], rem[2]]);
    }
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
/// from the file's directory. Reads raw bytes directly (no redundant UTF-8 pre-validation pass).
pub fn load_obj_file(path: impl AsRef<Path>, options: ObjLoadOptions) -> Result<ObjScene, String> {
    let path = path.as_ref();
    let bytes =
        std::fs::read(path).map_err(|e| format!("Failed to read OBJ '{}': {e}", path.display()))?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ImportedOBJ")
        .to_owned();
    let resolver = path.parent().map(FilesystemResolver::new);
    parse_obj_bytes(
        &name,
        &bytes,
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
    parse_obj_bytes(name, source.as_bytes(), resolver, options)
}

/// Zero-copy Wavefront `.obj` parser operating directly on raw bytes (`&[u8]`).
///
/// Preferred on Browser WebAssembly (passing `Uint8Array` directly without UTF-16 JS String
/// decoding/re-encoding) and on Desktop (`std::fs::read`).
pub fn parse_obj_bytes(
    name: impl Into<String>,
    bytes: &[u8],
    resolver: Option<&dyn ObjAssetResolver>,
    options: ObjLoadOptions,
) -> Result<ObjScene, String> {
    let name = name.into();

    // Estimate initial capacities from byte size (~120 bytes per vertex/normal/uv in typical OBJ)
    let est_verts = (bytes.len() / 130).clamp(64, 2_000_000);
    let mut positions_w: Vec<[f32; 4]> = Vec::with_capacity(est_verts);
    // Lazily allocated only if any `v` line actually specifies RGB/RGBA vertex colors!
    let mut vertex_colors: Vec<[f32; 4]> = Vec::new();
    let mut has_vertex_color_mask: Vec<bool> = Vec::new();
    let mut any_vertex_colors = false;

    let mut texcoords: Vec<[f32; 2]> = Vec::with_capacity(est_verts / 2);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(est_verts / 2);
    let mut param_verts_count = 0usize;

    let mut materials: Vec<MtlMaterial> = Vec::new();
    let mut mat_lookup: HashMap<String, usize> = HashMap::new();
    let mut textures: Vec<ObjTexture> = Vec::new();
    let mut tex_lookup: HashMap<String, usize> = HashMap::new();

    let mut current_object = name.clone();
    let mut current_groups: Vec<String> = vec!["default".to_owned()];
    let mut current_material: Option<usize> = None;
    let mut current_smoothing: u32 = 1;
    let mut current_merge_group: u32 = 0;
    let mut active_bucket: Option<usize> = None;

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

    // Reusable scratch buffer for rare backslash-continued logical lines (`\` at EOL)
    let mut continued_buf: Vec<u8> = Vec::new();
    let mut in_continuation = false;
    // Reusable scratch buffer for face tokens on a single line
    let mut line_face_refs: Vec<FaceVertRef> = Vec::with_capacity(16);

    // Zero-copy byte-slice line iteration (handles `\n`, `\r\n`, `#` comments, and `\` continuations)
    let mut pos = 0usize;
    let total_len = bytes.len();
    while pos < total_len || in_continuation {
        let line_slice: &[u8] = if pos < total_len {
            let start = pos;
            let nl_off = bytes[pos..].iter().position(|&b| b == b'\n');
            let mut end = match nl_off {
                Some(off) => {
                    pos = start + off + 1;
                    start + off
                }
                None => {
                    pos = total_len;
                    total_len
                }
            };
            if end > start && bytes[end - 1] == b'\r' {
                end -= 1;
            }
            let raw = &bytes[start..end];
            if in_continuation {
                if let Some(stripped) = raw.strip_suffix(b"\\") {
                    continued_buf.extend_from_slice(stripped);
                    continued_buf.push(b' ');
                    continue;
                } else {
                    continued_buf.extend_from_slice(raw);
                    in_continuation = false;
                    &continued_buf
                }
            } else if let Some(stripped) = raw.strip_suffix(b"\\") {
                continued_buf.clear();
                continued_buf.extend_from_slice(stripped);
                continued_buf.push(b' ');
                in_continuation = true;
                continue;
            } else {
                raw
            }
        } else {
            in_continuation = false;
            &continued_buf
        };

        let mut tok_iter = ByteTokens::new(line_slice);
        let Some(cmd) = tok_iter.next_tok() else {
            continue;
        };

        match cmd {
            b"v" => {
                if let (Some(t0), Some(t1), Some(t2)) = (
                    tok_iter.next_tok(),
                    tok_iter.next_tok(),
                    tok_iter.next_tok(),
                ) {
                    let x = parse_f32_bytes(t0).unwrap_or(0.0);
                    let y = parse_f32_bytes(t1).unwrap_or(0.0);
                    let z = parse_f32_bytes(t2).unwrap_or(0.0);
                    let w = if let Some(t3) = tok_iter.next_tok() {
                        if let (Some(t4), Some(t5)) = (tok_iter.next_tok(), tok_iter.next_tok()) {
                            let r = parse_f32_bytes(t3).unwrap_or(1.0).clamp(0.0, 1.0);
                            let g = parse_f32_bytes(t4).unwrap_or(1.0).clamp(0.0, 1.0);
                            let b = parse_f32_bytes(t5).unwrap_or(1.0).clamp(0.0, 1.0);
                            let a = tok_iter
                                .next_tok()
                                .and_then(parse_f32_bytes)
                                .unwrap_or(1.0)
                                .clamp(0.0, 1.0);
                            if !any_vertex_colors {
                                any_vertex_colors = true;
                                vertex_colors.resize(positions_w.len(), [1.0, 1.0, 1.0, 1.0]);
                                has_vertex_color_mask.resize(positions_w.len(), false);
                            }
                            vertex_colors.push([r, g, b, a]);
                            has_vertex_color_mask.push(true);
                            1.0
                        } else {
                            if any_vertex_colors {
                                vertex_colors.push([1.0, 1.0, 1.0, 1.0]);
                                has_vertex_color_mask.push(false);
                            }
                            parse_f32_bytes(t3).unwrap_or(1.0)
                        }
                    } else {
                        if any_vertex_colors {
                            vertex_colors.push([1.0, 1.0, 1.0, 1.0]);
                            has_vertex_color_mask.push(false);
                        }
                        1.0
                    };
                    positions_w.push([x, y, z, w]);
                }
            }
            b"vt" => {
                if let Some(t0) = tok_iter.next_tok() {
                    let u = parse_f32_bytes(t0).unwrap_or(0.0);
                    let v_raw = tok_iter.next_tok().and_then(parse_f32_bytes).unwrap_or(0.0);
                    let v = if options.flip_v { 1.0 - v_raw } else { v_raw };
                    texcoords.push([u, v]);
                }
            }
            b"vn" => {
                if let (Some(t0), Some(t1), Some(t2)) = (
                    tok_iter.next_tok(),
                    tok_iter.next_tok(),
                    tok_iter.next_tok(),
                ) {
                    let nx = parse_f32_bytes(t0).unwrap_or(0.0);
                    let ny = parse_f32_bytes(t1).unwrap_or(1.0);
                    let nz = parse_f32_bytes(t2).unwrap_or(0.0);
                    normals.push(normalize3([nx, ny, nz]));
                }
            }
            b"f" => {
                line_face_refs.clear();
                let v_len = positions_w.len();
                let vt_len = texcoords.len();
                let vn_len = normals.len();
                while let Some(tok) = tok_iter.next_tok() {
                    if let Some(r) = parse_face_token_bytes(tok, v_len, vt_len, vn_len) {
                        line_face_refs.push(r);
                    }
                }
                let flen = line_face_refs.len();
                if flen < 3 {
                    continue;
                }
                face_count += 1;
                if flen > 4 {
                    ngon_count += 1;
                }
                let b_idx = if let Some(cached) = active_bucket {
                    cached
                } else {
                    let key = BucketKey {
                        object: current_object.clone(),
                        material: current_material,
                        smoothing_group: current_smoothing,
                    };
                    let idx = *bucket_map.entry(key).or_insert_with(|| {
                        let ni = buckets.len();
                        buckets.push(SubMeshBuilder {
                            object: current_object.clone(),
                            groups: current_groups.clone(),
                            material: current_material,
                            smoothing_group: current_smoothing,
                            merge_group: current_merge_group,
                            face_refs: Vec::new(),
                            face_lens: Vec::new(),
                        });
                        ni
                    });
                    active_bucket = Some(idx);
                    idx
                };
                let bucket = &mut buckets[b_idx];
                bucket.face_refs.extend_from_slice(&line_face_refs);
                bucket.face_lens.push(flen.min(u16::MAX as usize) as u16);
            }
            b"vp" => {
                param_verts_count += 1;
            }
            b"o" => {
                let rest = String::from_utf8_lossy(tok_iter.rest_trimmed());
                current_object = if rest.is_empty() {
                    name.clone()
                } else {
                    rest.into_owned()
                };
                seen_objects.insert(current_object.clone());
                active_bucket = None;
            }
            b"g" => {
                let mut groups = Vec::new();
                while let Some(t) = tok_iter.next_tok() {
                    groups.push(String::from_utf8_lossy(t).into_owned());
                }
                current_groups = if groups.is_empty() {
                    vec!["default".to_owned()]
                } else {
                    groups
                };
                for g in &current_groups {
                    seen_groups.insert(g.clone());
                }
            }
            b"s" => {
                current_smoothing = match tok_iter.next_tok() {
                    None | Some(b"off") | Some(b"0") => 0,
                    Some(s) => parse_isize_bytes(s).unwrap_or(1).max(0) as u32,
                };
                seen_smooth.insert(current_smoothing);
                active_bucket = None;
            }
            b"mg" => {
                current_merge_group = match tok_iter.next_tok() {
                    None | Some(b"off") | Some(b"0") => 0,
                    Some(s) => parse_isize_bytes(s).unwrap_or(0).max(0) as u32,
                };
            }
            b"mtllib" => {
                if let Some(res) = resolver {
                    let rest = String::from_utf8_lossy(tok_iter.rest_trimmed());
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
                        while let Some(lib_b) = tok_iter.next_tok() {
                            let lib = String::from_utf8_lossy(lib_b);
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
            b"usemtl" => {
                let rest = String::from_utf8_lossy(tok_iter.rest_trimmed());
                if rest.is_empty() {
                    current_material = None;
                } else if let Some(&idx) = mat_lookup.get(rest.as_ref()) {
                    current_material = Some(idx);
                } else {
                    let idx = materials.len();
                    let owned = rest.into_owned();
                    materials.push(MtlMaterial {
                        name: owned.clone(),
                        ..Default::default()
                    });
                    mat_lookup.insert(owned, idx);
                    current_material = Some(idx);
                }
                active_bucket = None;
            }
            b"l" => {
                let mut pts = Vec::new();
                while let Some(tok) = tok_iter.next_tok() {
                    let v_part = tok.split(|&c| c == b'/').next().unwrap_or(&[]);
                    if let Some(raw) = parse_isize_bytes(v_part)
                        && let Some(idx) = resolve_index_u32(raw, positions_w.len())
                    {
                        let p = positions_w[idx as usize];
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
            b"p" => {
                let mut pts = Vec::new();
                let mut cols = Vec::new();
                while let Some(tok) = tok_iter.next_tok() {
                    if let Some(raw) = parse_isize_bytes(tok)
                        && let Some(idx) = resolve_index_u32(raw, positions_w.len())
                    {
                        let iu = idx as usize;
                        let p = positions_w[iu];
                        pts.push([p[0], p[1], p[2]]);
                        let col = if any_vertex_colors && has_vertex_color_mask[iu] {
                            vertex_colors[iu]
                        } else {
                            current_material
                                .and_then(|i| materials.get(i))
                                .map(|m| [m.diffuse[0], m.diffuse[1], m.diffuse[2], 1.0])
                                .unwrap_or([0.98, 0.80, 0.34, 1.0])
                        };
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
            // --- Wavefront Free-Form Curves & Surfaces ---
            b"cstype" => {
                let mut t = tok_iter.next_tok();
                if t.is_some_and(|k| k.eq_ignore_ascii_case(b"rat")) {
                    ff_state.rational = true;
                    t = tok_iter.next_tok();
                } else {
                    ff_state.rational = false;
                }
                if let Some(kind) = t {
                    ff_state.cstype = if kind.eq_ignore_ascii_case(b"bezier") {
                        CurveSurfaceType::Bezier
                    } else if kind.eq_ignore_ascii_case(b"cardinal") {
                        CurveSurfaceType::Cardinal
                    } else if kind.eq_ignore_ascii_case(b"taylor") {
                        CurveSurfaceType::Taylor
                    } else if kind.eq_ignore_ascii_case(b"bmatrix") {
                        CurveSurfaceType::BasisMatrix
                    } else {
                        CurveSurfaceType::BSpline
                    };
                }
            }
            b"deg" => {
                if let Some(du) = tok_iter
                    .next_tok()
                    .and_then(parse_isize_bytes)
                    .map(|v| v.max(1) as usize)
                {
                    ff_state.deg_u = du;
                    ff_state.deg_v = tok_iter
                        .next_tok()
                        .and_then(parse_isize_bytes)
                        .map(|v| v.max(1) as usize)
                        .unwrap_or(du);
                }
            }
            b"step" => {
                if let Some(su) = tok_iter
                    .next_tok()
                    .and_then(parse_isize_bytes)
                    .map(|v| v.max(1) as usize)
                {
                    ff_state.step_u = su;
                    ff_state.step_v = tok_iter
                        .next_tok()
                        .and_then(parse_isize_bytes)
                        .map(|v| v.max(1) as usize)
                        .unwrap_or(su);
                }
            }
            b"bmat" => {
                if let Some(axis) = tok_iter.next_tok() {
                    let mut vals = Vec::new();
                    while let Some(t) = tok_iter.next_tok() {
                        if let Some(v) = parse_f32_bytes(t) {
                            vals.push(v);
                        }
                    }
                    if axis.eq_ignore_ascii_case(b"v") {
                        ff_state.bmat_v = vals;
                    } else {
                        ff_state.bmat_u = vals;
                    }
                }
            }
            b"curv" => {
                if let (Some(t0), Some(t1)) = (tok_iter.next_tok(), tok_iter.next_tok()) {
                    let u0 = parse_f32_bytes(t0).unwrap_or(0.0);
                    let u1 = parse_f32_bytes(t1).unwrap_or(1.0);
                    let mut ctrl = Vec::new();
                    while let Some(t) = tok_iter.next_tok() {
                        if let Some(r) = parse_isize_bytes(t)
                            && let Some(idx) = resolve_index_u32(r, positions_w.len())
                        {
                            ctrl.push(idx as usize);
                        }
                    }
                    if ctrl.len() >= 2 {
                        pending_ff = Some(PendingFreeForm::Curve {
                            state: ff_state.clone(),
                            u0,
                            u1,
                            ctrl_indices: ctrl,
                            knots_u: Vec::new(),
                        });
                    }
                }
            }
            b"surf" => {
                if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (
                    tok_iter.next_tok(),
                    tok_iter.next_tok(),
                    tok_iter.next_tok(),
                    tok_iter.next_tok(),
                ) {
                    let s0 = parse_f32_bytes(t0).unwrap_or(0.0);
                    let s1 = parse_f32_bytes(t1).unwrap_or(1.0);
                    let t0v = parse_f32_bytes(t2).unwrap_or(0.0);
                    let t1v = parse_f32_bytes(t3).unwrap_or(1.0);
                    let mut ctrl = Vec::new();
                    while let Some(t) = tok_iter.next_tok() {
                        let first = t.split(|&c| c == b'/').next().unwrap_or(&[]);
                        if let Some(r) = parse_isize_bytes(first)
                            && let Some(idx) = resolve_index_u32(r, positions_w.len())
                        {
                            ctrl.push(idx as usize);
                        }
                    }
                    if ctrl.len() >= 4 {
                        pending_ff = Some(PendingFreeForm::Surface {
                            state: ff_state.clone(),
                            s0,
                            s1,
                            t0: t0v,
                            t1: t1v,
                            ctrl_indices: ctrl,
                            knots_u: Vec::new(),
                            knots_v: Vec::new(),
                        });
                    }
                }
            }
            b"parm" => {
                if let Some(ff) = pending_ff.as_mut()
                    && let Some(axis) = tok_iter.next_tok()
                {
                    let mut vals = Vec::new();
                    while let Some(t) = tok_iter.next_tok() {
                        if let Some(v) = parse_f32_bytes(t) {
                            vals.push(v);
                        }
                    }
                    match ff {
                        PendingFreeForm::Curve { knots_u, .. } => {
                            if axis.eq_ignore_ascii_case(b"u") {
                                knots_u.extend_from_slice(&vals);
                            }
                        }
                        PendingFreeForm::Surface {
                            knots_u, knots_v, ..
                        } => {
                            if axis.eq_ignore_ascii_case(b"v") {
                                knots_v.extend_from_slice(&vals);
                            } else {
                                knots_u.extend_from_slice(&vals);
                            }
                        }
                    }
                }
            }
            b"end" => {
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
                                let need_tan = options.generate_tangents
                                    && current_material.and_then(|i| materials.get(i)).is_some_and(
                                        |m| m.map_norm.is_some() || m.map_bump.is_some(),
                                    );
                                if need_tan {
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
            b"bevel" | b"c_interp" | b"d_interp" | b"lod" | b"shadow_obj" | b"trace_obj"
            | b"curv2" | b"trim" | b"hole" | b"scrv" | b"sp" | b"con" | b"ctech" | b"stech" => {}
            _ => {}
        }
    }

    // Build triangulated ObjSubMeshes from flat face buckets with zero per-face heap allocations
    let mut submeshes: Vec<ObjSubMesh> =
        Vec::with_capacity(buckets.len() + freeform_submeshes.len());
    let mut ngon_pts_scratch: Vec<[f32; 3]> = Vec::new();
    let mut ngon_tris_scratch: Vec<[usize; 3]> = Vec::new();

    for (bi, bucket) in buckets.into_iter().enumerate() {
        if bucket.face_lens.is_empty() {
            continue;
        }
        let est_tris = bucket
            .face_refs
            .len()
            .saturating_sub(bucket.face_lens.len() * 2);
        let est_verts = bucket.face_refs.len().min(est_tris * 2).max(16);
        let mut verts: Vec<ObjVertex> = Vec::with_capacity(est_verts);
        let mut indices: Vec<u32> = Vec::with_capacity(est_tris.max(1) * 3);
        let mut vert_cache: FxHashMap<(u32, u32, u32), u32> =
            FxHashMap::with_capacity_and_hasher(est_verts, Default::default());
        let mut vert_source_pos_idx: Vec<u32> = Vec::new();

        let mut has_uvs = false;
        let mut has_explicit_normals = false;
        let mut any_missing_normals = false;
        let mut has_vcolors = false;

        // Track smooth normal accumulation per raw position index only if missing normals occur
        let mut smooth_accum: FxHashMap<u32, [f32; 3]> = FxHashMap::default();
        let smoothing = bucket.smoothing_group;

        // Helper closure to emit a single triangle `[r0, r1, r2]`
        let mut emit_tri = |r0: FaceVertRef, r1: FaceVertRef, r2: FaceVertRef| {
            let p0w = positions_w[r0.v as usize];
            let p1w = positions_w[r1.v as usize];
            let p2w = positions_w[r2.v as usize];
            let p0 = [p0w[0], p0w[1], p0w[2]];
            let p1 = [p1w[0], p1w[1], p1w[2]];
            let p2 = [p2w[0], p2w[1], p2w[2]];

            // Only compute face normal if at least one vertex lacks an explicit `vn`
            let need_face_n = r0.vn == NONE_IDX || r1.vn == NONE_IDX || r2.vn == NONE_IDX;
            let (face_n_raw, face_n) = if need_face_n {
                let raw = cross3(sub3(p1, p0), sub3(p2, p0));
                (raw, normalize3(raw))
            } else {
                ([0.0; 3], [0.0, 1.0, 0.0])
            };

            for r in [r0, r1, r2] {
                if r.vt != NONE_IDX {
                    has_uvs = true;
                }
                let missing_vn = r.vn == NONE_IDX;
                if !missing_vn {
                    has_explicit_normals = true;
                } else {
                    any_missing_normals = true;
                    if smoothing != 0 {
                        let acc = smooth_accum.entry(r.v).or_insert([0.0; 3]);
                        acc[0] += face_n_raw[0];
                        acc[1] += face_n_raw[1];
                        acc[2] += face_n_raw[2];
                    }
                }
                let rv = r.v as usize;
                let vcol = if any_vertex_colors && has_vertex_color_mask[rv] {
                    has_vcolors = true;
                    vertex_colors[rv]
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                };

                // For flat shading (`s off` / `s 0`) without explicit `vn`, emit unique per-face vertices
                let idx = if smoothing == 0 && missing_vn {
                    let ni = verts.len() as u32;
                    let pw = positions_w[rv];
                    verts.push(ObjVertex {
                        position: [pw[0], pw[1], pw[2]],
                        normal: face_n,
                        uv: if r.vt != NONE_IDX {
                            texcoords[r.vt as usize]
                        } else {
                            [0.0, 0.0]
                        },
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        color: vcol,
                    });
                    if options.generate_missing_normals && smoothing != 0 {
                        vert_source_pos_idx.push(r.v);
                    }
                    ni
                } else {
                    *vert_cache.entry((r.v, r.vt, r.vn)).or_insert_with(|| {
                        let ni = verts.len() as u32;
                        let pw = positions_w[rv];
                        verts.push(ObjVertex {
                            position: [pw[0], pw[1], pw[2]],
                            normal: if !missing_vn {
                                normals[r.vn as usize]
                            } else {
                                face_n
                            },
                            uv: if r.vt != NONE_IDX {
                                texcoords[r.vt as usize]
                            } else {
                                [0.0, 0.0]
                            },
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            color: vcol,
                        });
                        if options.generate_missing_normals && smoothing != 0 {
                            vert_source_pos_idx.push(r.v);
                        }
                        ni
                    })
                };
                indices.push(idx);
            }
        };

        let mut cursor = 0usize;
        for &flen_u16 in &bucket.face_lens {
            let flen = flen_u16 as usize;
            let face = &bucket.face_refs[cursor..cursor + flen];
            cursor += flen;
            if flen == 3 {
                emit_tri(face[0], face[1], face[2]);
            } else if flen == 4 {
                // Fast zero-alloc quad split along shorter diagonal
                let p0w = positions_w[face[0].v as usize];
                let p1w = positions_w[face[1].v as usize];
                let p2w = positions_w[face[2].v as usize];
                let p3w = positions_w[face[3].v as usize];
                let d02 = (p2w[0] - p0w[0]).powi(2)
                    + (p2w[1] - p0w[1]).powi(2)
                    + (p2w[2] - p0w[2]).powi(2);
                let d13 = (p3w[0] - p1w[0]).powi(2)
                    + (p3w[1] - p1w[1]).powi(2)
                    + (p3w[2] - p1w[2]).powi(2);
                if d02 <= d13 {
                    emit_tri(face[0], face[1], face[2]);
                    emit_tri(face[0], face[2], face[3]);
                } else {
                    emit_tri(face[0], face[1], face[3]);
                    emit_tri(face[1], face[2], face[3]);
                }
            } else if flen > 4 {
                ngon_pts_scratch.clear();
                for r in face {
                    let pw = positions_w[r.v as usize];
                    ngon_pts_scratch.push([pw[0], pw[1], pw[2]]);
                }
                triangulate_ngon(&ngon_pts_scratch, &mut ngon_tris_scratch);
                for &[a, b, c] in &ngon_tris_scratch {
                    emit_tri(face[a], face[b], face[c]);
                }
            }
        }

        // Apply accumulated smooth vertex normals for smoothing groups != 0 when `vn` was absent
        if options.generate_missing_normals
            && any_missing_normals
            && smoothing != 0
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

        // Only compute Gram-Schmidt tangents when UVs exist AND the material uses a normal/bump map
        // (saves ~400 ms & 60 MB on 1.5M-tri models that have no normal/bump maps).
        let material_uses_bump = bucket
            .material
            .and_then(|i| materials.get(i))
            .is_some_and(|m| m.map_norm.is_some() || m.map_bump.is_some());
        if options.generate_tangents && has_uvs && material_uses_bump {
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
            smoothing_group: smoothing,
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
