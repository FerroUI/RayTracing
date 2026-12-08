//! Complete Wavefront `.mtl` material library parser & pluggable asset/texture loader.
//!
//! Supports classic Wavefront MTL (`Ka`, `Kd`, `Ks`, `Ke`, `Tf`, `Ns`, `Ni`, `d`, `d -halo`,
//! `Tr`, `illum 0..=10`, `sharpness`), modern PBR extensions (`Pr`, `Pm`, `Ps`, `Pc`, `Pcr`,
//! `aniso`, `anisor`), all texture map directives (`map_Ka`, `map_Kd`, `map_Ks`, `map_Ns`,
//! `map_Ke`, `map_d`, `map_Bump`/`bump`, `norm`/`map_Kn`, `disp`, `decal`, `map_Pr`, `map_Pm`,
//! `map_Ps`, `refl`), and all Wavefront texture modifier options (`-o`, `-s`, `-t`, `-bm`,
//! `-mm`, `-clamp`, `-blendu`, `-blendv`, `-imfchan`, `-type`).

use crate::types::{MtlMaterial, MtlTextureMap, ObjTexture};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Pluggable asset loader for resolving `.mtl` libraries and texture files from disk or memory
/// (enabling identical OBJ+MTL loading on both Desktop filesystems and Browser drag-and-drop).
pub trait ObjAssetResolver {
    fn load_text(&self, relative_path: &str) -> Option<String>;
    fn load_bytes(&self, relative_path: &str) -> Option<Vec<u8>>;
    fn load_decoded_texture(&self, _relative_path: &str) -> Option<ObjTexture> {
        None
    }
}

/// Filesystem asset resolver rooted at the `.obj` file's parent directory.
pub struct FilesystemResolver {
    base_dir: PathBuf,
}

impl FilesystemResolver {
    pub fn new(base_dir: impl AsRef<Path>) -> Self {
        Self {
            base_dir: base_dir.as_ref().to_path_buf(),
        }
    }

    fn resolve_path(&self, rel: &str) -> PathBuf {
        let normalized = rel.replace('\\', "/");
        let p = Path::new(&normalized);
        if p.is_absolute() && p.exists() {
            return p.to_path_buf();
        }
        let direct = self.base_dir.join(p);
        if direct.exists() {
            return direct;
        }
        // Fallback: check filename only in base_dir (common in cross-platform exported OBJ/MTL)
        if let Some(fname) = p.file_name() {
            let flat = self.base_dir.join(fname);
            if flat.exists() {
                return flat;
            }
        }
        direct
    }
}

impl ObjAssetResolver for FilesystemResolver {
    fn load_text(&self, relative_path: &str) -> Option<String> {
        std::fs::read_to_string(self.resolve_path(relative_path)).ok()
    }

    fn load_bytes(&self, relative_path: &str) -> Option<Vec<u8>> {
        std::fs::read(self.resolve_path(relative_path)).ok()
    }
}

/// In-memory asset resolver for Browser drag-and-drop uploads, embedded showcases, and unit tests.
#[derive(Default)]
pub struct MemoryAssetResolver {
    texts: HashMap<String, String>,
    blobs: HashMap<String, Vec<u8>>,
    textures: HashMap<String, ObjTexture>,
}

impl MemoryAssetResolver {
    pub fn new() -> Self {
        Self::default()
    }

    fn key(path: &str) -> String {
        path.replace('\\', "/")
            .rsplit('/')
            .next()
            .unwrap_or(path)
            .to_ascii_lowercase()
    }

    pub fn insert_text(&mut self, name: impl Into<String>, content: impl Into<String>) {
        self.texts.insert(Self::key(&name.into()), content.into());
    }

    pub fn insert_bytes(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.blobs.insert(Self::key(&name.into()), bytes);
    }

    pub fn insert_texture(&mut self, name: impl Into<String>, tex: ObjTexture) {
        self.textures.insert(Self::key(&name.into()), tex);
    }
}

impl ObjAssetResolver for MemoryAssetResolver {
    fn load_text(&self, relative_path: &str) -> Option<String> {
        self.texts.get(&Self::key(relative_path)).cloned()
    }

    fn load_bytes(&self, relative_path: &str) -> Option<Vec<u8>> {
        self.blobs.get(&Self::key(relative_path)).cloned()
    }

    fn load_decoded_texture(&self, relative_path: &str) -> Option<ObjTexture> {
        self.textures.get(&Self::key(relative_path)).cloned()
    }
}

/// Join Wavefront backslash-continued logical lines cleanly.
pub(crate) fn join_continued_lines(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for raw in source.lines() {
        let line = raw.trim_end_matches('\r');
        if let Some(stripped) = line.strip_suffix('\\') {
            current.push_str(stripped);
            current.push(' ');
        } else if current.is_empty() {
            out.push(line.to_owned());
        } else {
            current.push_str(line);
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn parse_f32(s: &str, default: f32) -> f32 {
    s.parse::<f32>().unwrap_or(default)
}

fn parse_rgb(tokens: &[&str], default: [f32; 3]) -> [f32; 3] {
    if tokens.is_empty() {
        return default;
    }
    // Support `Kd spectral ...` or `Kd xyz x y z` gracefully
    if tokens[0].eq_ignore_ascii_case("xyz") {
        let x = tokens.get(1).map(|s| parse_f32(s, 0.5)).unwrap_or(0.5);
        let y = tokens.get(2).map(|s| parse_f32(s, x)).unwrap_or(x);
        let z = tokens.get(3).map(|s| parse_f32(s, y)).unwrap_or(y);
        // Approximate CIE XYZ -> linear sRGB
        return [
            (3.2406 * x - 1.5372 * y - 0.4986 * z).clamp(0.0, 1.0),
            (-0.9689 * x + 1.8758 * y + 0.0415 * z).clamp(0.0, 1.0),
            (0.0557 * x - 0.2040 * y + 1.0570 * z).clamp(0.0, 1.0),
        ];
    }
    if tokens[0].eq_ignore_ascii_case("spectral") {
        return default;
    }
    let r = parse_f32(tokens[0], default[0]);
    let g = tokens.get(1).map(|s| parse_f32(s, r)).unwrap_or(r);
    let b = tokens.get(2).map(|s| parse_f32(s, g)).unwrap_or(g);
    [r, g, b]
}

/// Parse a Wavefront MTL texture map line with full option support (`-o`, `-s`, `-t`, `-bm`,
/// `-mm`, `-clamp`, `-blendu`, `-blendv`, `-imfchan`, `-type`, `-cc`, `-boost`, `-texres`).
fn parse_texture_map(rest: &str) -> Option<MtlTextureMap> {
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    let mut map = MtlTextureMap::default();
    let mut i = 0usize;
    let mut path_parts: Vec<&str> = Vec::new();

    while i < tokens.len() {
        let tok = tokens[i];
        if path_parts.is_empty() && tok.starts_with('-') {
            match tok {
                "-o" => {
                    i += 1;
                    for c in 0..3 {
                        if let Some(v) = tokens.get(i).and_then(|s| s.parse::<f32>().ok()) {
                            map.offset[c] = v;
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    continue;
                }
                "-s" => {
                    i += 1;
                    let mut parsed = 0usize;
                    for c in 0..3 {
                        if let Some(v) = tokens.get(i).and_then(|s| s.parse::<f32>().ok()) {
                            map.scale[c] = v;
                            i += 1;
                            parsed += 1;
                        } else {
                            break;
                        }
                    }
                    if parsed == 1 {
                        map.scale[1] = map.scale[0];
                    }
                    continue;
                }
                "-t" => {
                    i += 1;
                    for c in 0..3 {
                        if let Some(v) = tokens.get(i).and_then(|s| s.parse::<f32>().ok()) {
                            map.turbulence[c] = v;
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    continue;
                }
                "-bm" => {
                    if let Some(v) = tokens.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                        map.bump_multiplier = v;
                        i += 2;
                        continue;
                    }
                }
                "-mm" => {
                    if let Some(base) = tokens.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                        map.brightness_contrast[0] = base;
                        i += 2;
                        if let Some(gain) = tokens.get(i).and_then(|s| s.parse::<f32>().ok()) {
                            map.brightness_contrast[1] = gain;
                            i += 1;
                        }
                        continue;
                    }
                }
                "-clamp" => {
                    if let Some(v) = tokens.get(i + 1) {
                        map.clamp = v.eq_ignore_ascii_case("on") || *v == "1";
                        i += 2;
                        continue;
                    }
                }
                "-blendu" => {
                    if let Some(v) = tokens.get(i + 1) {
                        map.blend_u = !v.eq_ignore_ascii_case("off");
                        i += 2;
                        continue;
                    }
                }
                "-blendv" => {
                    if let Some(v) = tokens.get(i + 1) {
                        map.blend_v = !v.eq_ignore_ascii_case("off");
                        i += 2;
                        continue;
                    }
                }
                "-imfchan" => {
                    if let Some(v) = tokens.get(i + 1) {
                        map.channel = v.chars().next();
                        i += 2;
                        continue;
                    }
                }
                "-type" => {
                    if let Some(v) = tokens.get(i + 1) {
                        map.refl_type = Some((*v).to_owned());
                        i += 2;
                        continue;
                    }
                }
                "-cc" | "-boost" | "-texres" => {
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        path_parts.push(tok);
        i += 1;
    }

    if path_parts.is_empty() {
        return None;
    }
    map.path = path_parts.join(" ").trim_matches('"').to_owned();
    Some(map)
}

/// Decode raw image bytes (PNG/JPEG/BMP/TGA/GIF on desktop, plus pure-Rust TGA/BMP/PPM everywhere!).
pub fn decode_texture_bytes(name: &str, bytes: &[u8], srgb: bool) -> Option<ObjTexture> {
    #[cfg(not(target_os = "emscripten"))]
    if let Ok(img) = image::load_from_memory(bytes) {
        let rgba = img.to_rgba8();
        return Some(ObjTexture {
            name: name.to_owned(),
            width: rgba.width(),
            height: rgba.height(),
            rgba8: rgba.into_raw(),
            srgb,
        });
    }

    // Pure-Rust fallback decoders (work identically on Browser Emscripten WASM & headless!)
    if let Some(t) = decode_ppm_p6(name, bytes, srgb) {
        return Some(t);
    }
    if let Some(t) = decode_tga_uncompressed(name, bytes, srgb) {
        return Some(t);
    }
    if let Some(t) = decode_bmp_24_32(name, bytes, srgb) {
        return Some(t);
    }
    None
}

fn decode_ppm_p6(name: &str, bytes: &[u8], srgb: bool) -> Option<ObjTexture> {
    if !bytes.starts_with(b"P6") {
        return None;
    }
    let mut pos = 2usize;
    let mut nums = Vec::with_capacity(3);
    while nums.len() < 3 && pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < bytes.len() && bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        let start = pos;
        while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let s = std::str::from_utf8(&bytes[start..pos]).ok()?;
        nums.push(s.parse::<u32>().ok()?);
    }
    if nums.len() != 3 || pos >= bytes.len() {
        return None;
    }
    pos += 1; // single whitespace separator after maxval
    let (w, h) = (nums[0], nums[1]);
    let expected = (w as usize).checked_mul(h as usize)?.checked_mul(3)?;
    if bytes.len() < pos + expected {
        return None;
    }
    let mut rgba8 = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for rgb in bytes[pos..pos + expected].as_chunks::<3>().0 {
        rgba8.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
    }
    Some(ObjTexture {
        name: name.to_owned(),
        width: w,
        height: h,
        rgba8,
        srgb,
    })
}

fn decode_tga_uncompressed(name: &str, bytes: &[u8], srgb: bool) -> Option<ObjTexture> {
    if bytes.len() < 18 {
        return None;
    }
    let id_len = bytes[0] as usize;
    let color_map_type = bytes[1];
    let image_type = bytes[2];
    if color_map_type != 0 || (image_type != 2 && image_type != 3) {
        return None;
    }
    let w = u16::from_le_bytes([bytes[12], bytes[13]]) as u32;
    let h = u16::from_le_bytes([bytes[14], bytes[15]]) as u32;
    let bpp = bytes[16];
    let desc = bytes[17];
    let top_origin = (desc & 0x20) != 0;
    let channels = (bpp / 8) as usize;
    if w == 0 || h == 0 || !matches!(channels, 1 | 3 | 4) {
        return None;
    }
    let start = 18 + id_len;
    let expected = (w as usize)
        .checked_mul(h as usize)?
        .checked_mul(channels)?;
    if bytes.len() < start + expected {
        return None;
    }
    let src = &bytes[start..start + expected];
    let mut rgba8 = vec![255u8; (w as usize) * (h as usize) * 4];
    for y in 0..h as usize {
        let dst_y = if top_origin { y } else { h as usize - 1 - y };
        for x in 0..w as usize {
            let so = (y * w as usize + x) * channels;
            let doff = (dst_y * w as usize + x) * 4;
            match channels {
                1 => {
                    let v = src[so];
                    rgba8[doff..doff + 4].copy_from_slice(&[v, v, v, 255]);
                }
                3 => {
                    rgba8[doff..doff + 4].copy_from_slice(&[
                        src[so + 2],
                        src[so + 1],
                        src[so],
                        255,
                    ]);
                }
                4 => {
                    rgba8[doff..doff + 4].copy_from_slice(&[
                        src[so + 2],
                        src[so + 1],
                        src[so],
                        src[so + 3],
                    ]);
                }
                _ => {}
            }
        }
    }
    Some(ObjTexture {
        name: name.to_owned(),
        width: w,
        height: h,
        rgba8,
        srgb,
    })
}

fn decode_bmp_24_32(name: &str, bytes: &[u8], srgb: bool) -> Option<ObjTexture> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return None;
    }
    let data_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let h_signed = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let comp = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if w <= 0 || h_signed == 0 || comp != 0 || (bpp != 24 && bpp != 32) {
        return None;
    }
    let w = w as usize;
    let h = h_signed.unsigned_abs() as usize;
    let top_down = h_signed < 0;
    let ch = (bpp / 8) as usize;
    let row_stride = (w * ch).div_ceil(4) * 4;
    if bytes.len() < data_offset + row_stride * h {
        return None;
    }
    let mut rgba8 = vec![255u8; w * h * 4];
    for y in 0..h {
        let dst_y = if top_down { y } else { h - 1 - y };
        for x in 0..w {
            let so = data_offset + y * row_stride + x * ch;
            let doff = (dst_y * w + x) * 4;
            let a = if ch == 4 { bytes[so + 3] } else { 255 };
            rgba8[doff..doff + 4].copy_from_slice(&[bytes[so + 2], bytes[so + 1], bytes[so], a]);
        }
    }
    Some(ObjTexture {
        name: name.to_owned(),
        width: w as u32,
        height: h as u32,
        rgba8,
        srgb,
    })
}

/// Parse an entire `.mtl` text file and resolve any referenced textures through `resolver`.
pub fn parse_mtl(
    source: &str,
    resolver: Option<&dyn ObjAssetResolver>,
    materials: &mut Vec<MtlMaterial>,
    mat_lookup: &mut HashMap<String, usize>,
    textures: &mut Vec<ObjTexture>,
    tex_lookup: &mut HashMap<String, usize>,
) {
    let mut current: Option<MtlMaterial> = None;

    let mut resolve_tex = |map: &mut MtlTextureMap, srgb: bool| {
        if map.path.is_empty() {
            return;
        }
        let key = format!("{}|{}", map.path.to_ascii_lowercase(), srgb);
        if let Some(&idx) = tex_lookup.get(&key) {
            map.texture_index = Some(idx);
            return;
        }
        let Some(res) = resolver else { return };
        if let Some(mut decoded) = res.load_decoded_texture(&map.path) {
            decoded.srgb = srgb;
            let idx = textures.len();
            textures.push(decoded);
            tex_lookup.insert(key, idx);
            map.texture_index = Some(idx);
            return;
        }
        if let Some(bytes) = res.load_bytes(&map.path)
            && let Some(decoded) = decode_texture_bytes(&map.path, &bytes, srgb)
        {
            let idx = textures.len();
            textures.push(decoded);
            tex_lookup.insert(key, idx);
            map.texture_index = Some(idx);
        }
    };

    let flush = |cur: &mut Option<MtlMaterial>,
                 materials: &mut Vec<MtlMaterial>,
                 mat_lookup: &mut HashMap<String, usize>| {
        if let Some(m) = cur.take() {
            let key = m.name.clone();
            if let Some(&existing) = mat_lookup.get(&key) {
                materials[existing] = m;
            } else {
                let idx = materials.len();
                materials.push(m);
                mat_lookup.insert(key, idx);
            }
        }
    };

    for line in join_continued_lines(source) {
        let stripped = line.split('#').next().unwrap_or("").trim();
        if stripped.is_empty() {
            continue;
        }
        let mut split = stripped.splitn(2, char::is_whitespace);
        let cmd = split.next().unwrap_or("").trim();
        let rest = split.next().unwrap_or("").trim();

        if cmd.eq_ignore_ascii_case("newmtl") {
            flush(&mut current, materials, mat_lookup);
            current = Some(MtlMaterial {
                name: if rest.is_empty() {
                    "unnamed".to_owned()
                } else {
                    rest.to_owned()
                },
                ..Default::default()
            });
            continue;
        }

        let Some(mat) = current.as_mut() else {
            continue;
        };
        let toks: Vec<&str> = rest.split_whitespace().collect();

        match cmd {
            "Ka" | "ka" => mat.ambient = parse_rgb(&toks, mat.ambient),
            "Kd" | "kd" => mat.diffuse = parse_rgb(&toks, mat.diffuse),
            "Ks" | "ks" => mat.specular = parse_rgb(&toks, mat.specular),
            "Ke" | "ke" => mat.emissive = parse_rgb(&toks, mat.emissive),
            "Tf" | "tf" => mat.transmission_filter = parse_rgb(&toks, mat.transmission_filter),
            "Ns" | "ns" => {
                if let Some(s) = toks.first() {
                    mat.shininess = parse_f32(s, mat.shininess).clamp(0.0, 2000.0);
                }
            }
            "Ni" | "ni" => {
                if let Some(s) = toks.first() {
                    mat.ior = parse_f32(s, mat.ior).clamp(0.001, 10.0);
                }
            }
            "d" => {
                if toks.first().is_some_and(|t| *t == "-halo") {
                    mat.dissolve_halo = true;
                    if let Some(s) = toks.get(1) {
                        mat.dissolve = parse_f32(s, mat.dissolve).clamp(0.0, 1.0);
                    }
                } else if let Some(s) = toks.first() {
                    mat.dissolve = parse_f32(s, mat.dissolve).clamp(0.0, 1.0);
                }
            }
            "Tr" | "tr" => {
                if let Some(s) = toks.first() {
                    mat.dissolve = (1.0 - parse_f32(s, 0.0)).clamp(0.0, 1.0);
                }
            }
            "illum" => {
                if let Some(s) = toks.first() {
                    mat.illum = s.parse::<u32>().unwrap_or(2);
                }
            }
            "sharpness" => {
                if let Some(s) = toks.first() {
                    mat.sharpness = parse_f32(s, 60.0).clamp(0.0, 1000.0);
                }
            }
            // PBR Wavefront MTL extensions
            "Pr" => {
                if let Some(s) = toks.first() {
                    mat.roughness = Some(parse_f32(s, 0.5).clamp(0.0, 1.0));
                }
            }
            "Pm" => {
                if let Some(s) = toks.first() {
                    mat.metallic = Some(parse_f32(s, 0.0).clamp(0.0, 1.0));
                }
            }
            "Ps" => {
                if let Some(s) = toks.first() {
                    mat.sheen = parse_f32(s, 0.0).clamp(0.0, 1.0);
                }
            }
            "Pc" => {
                if let Some(s) = toks.first() {
                    mat.clearcoat_thickness = parse_f32(s, 0.0).clamp(0.0, 1.0);
                }
            }
            "Pcr" => {
                if let Some(s) = toks.first() {
                    mat.clearcoat_roughness = parse_f32(s, 0.08).clamp(0.02, 1.0);
                }
            }
            "aniso" => {
                if let Some(s) = toks.first() {
                    mat.anisotropy = parse_f32(s, 0.0).clamp(0.0, 1.0);
                }
            }
            "anisor" => {
                if let Some(s) = toks.first() {
                    mat.anisotropy_rotation = parse_f32(s, 0.0).clamp(0.0, 1.0);
                }
            }
            // Texture maps
            "map_Ka" | "map_ka" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, true);
                    mat.map_ka = Some(m);
                }
            }
            "map_Kd" | "map_kd" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, true);
                    mat.map_kd = Some(m);
                }
            }
            "map_Ks" | "map_ks" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, true);
                    mat.map_ks = Some(m);
                }
            }
            "map_Ns" | "map_ns" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, false);
                    mat.map_ns = Some(m);
                }
            }
            "map_Ke" | "map_ke" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, true);
                    mat.map_ke = Some(m);
                }
            }
            "map_d" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, false);
                    mat.map_d = Some(m);
                }
            }
            "map_Bump" | "map_bump" | "bump" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, false);
                    mat.map_bump = Some(m);
                }
            }
            "norm" | "map_Kn" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, false);
                    mat.map_norm = Some(m);
                }
            }
            "disp" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, false);
                    mat.map_disp = Some(m);
                }
            }
            "decal" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, true);
                    mat.map_decal = Some(m);
                }
            }
            "map_Pr" | "map_pr" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, false);
                    mat.map_pr = Some(m);
                }
            }
            "map_Pm" | "map_pm" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, false);
                    mat.map_pm = Some(m);
                }
            }
            "map_Ps" | "map_ps" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, false);
                    mat.map_ps = Some(m);
                }
            }
            "refl" => {
                if let Some(mut m) = parse_texture_map(rest) {
                    resolve_tex(&mut m, true);
                    mat.map_refl = Some(m);
                }
            }
            _ => {}
        }
    }

    flush(&mut current, materials, mat_lookup);
}
