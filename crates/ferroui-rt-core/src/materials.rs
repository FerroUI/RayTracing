//! Physically-based material editor helpers, curated material swatches, and spherical
//! sky/sun environment rig presets.

use progpu::ray_tracing::{RayTracingMaterial, RayTracingSky};

/// High-level shader category for the studio material inspector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaterialKind {
    Diffuse,
    Metallic,
    Dielectric,
    Emissive,
    Checkerboard,
}

impl MaterialKind {
    pub const ALL: [Self; 5] = [
        Self::Diffuse,
        Self::Metallic,
        Self::Dielectric,
        Self::Emissive,
        Self::Checkerboard,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Diffuse => "Diffuse",
            Self::Metallic => "Metallic",
            Self::Dielectric => "Glass",
            Self::Emissive => "Emissive",
            Self::Checkerboard => "Checker",
        }
    }

    pub fn of(mat: &RayTracingMaterial) -> Self {
        match mat {
            RayTracingMaterial::Diffuse { .. } => Self::Diffuse,
            RayTracingMaterial::Metallic { .. } => Self::Metallic,
            RayTracingMaterial::Dielectric { .. } => Self::Dielectric,
            RayTracingMaterial::Emissive { .. } => Self::Emissive,
            RayTracingMaterial::Checkerboard { .. } => Self::Checkerboard,
        }
    }

    /// Convert an existing material into this shader kind while preserving base color.
    pub fn convert(self, current: &RayTracingMaterial) -> RayTracingMaterial {
        let color = material_albedo(current);
        let rough = material_roughness(current);
        match self {
            Self::Diffuse => RayTracingMaterial::Diffuse { albedo: color },
            Self::Metallic => RayTracingMaterial::Metallic {
                albedo: color,
                roughness: rough.min(0.45),
            },
            Self::Dielectric => RayTracingMaterial::Dielectric {
                albedo: [color[0].max(0.82), color[1].max(0.86), color[2].max(0.88)],
                ior: 1.52,
                roughness: rough.min(0.15),
            },
            Self::Emissive => RayTracingMaterial::Emissive {
                color,
                intensity: 6.5,
            },
            Self::Checkerboard => RayTracingMaterial::Checkerboard {
                color_a: color,
                color_b: [0.14, 0.16, 0.2],
                scale: 1.5,
                roughness: rough,
            },
        }
    }
}

/// Read the primary RGB albedo / color of any [`RayTracingMaterial`].
pub fn material_albedo(mat: &RayTracingMaterial) -> [f32; 3] {
    match *mat {
        RayTracingMaterial::Diffuse { albedo }
        | RayTracingMaterial::Metallic { albedo, .. }
        | RayTracingMaterial::Dielectric { albedo, .. } => albedo,
        RayTracingMaterial::Emissive { color, .. } => color,
        RayTracingMaterial::Checkerboard { color_a, .. } => color_a,
    }
}

/// Update the primary RGB albedo / color of any [`RayTracingMaterial`].
pub fn set_material_albedo(mat: &mut RayTracingMaterial, rgb: [f32; 3]) {
    let clamped = [
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
    ];
    match mat {
        RayTracingMaterial::Diffuse { albedo }
        | RayTracingMaterial::Metallic { albedo, .. }
        | RayTracingMaterial::Dielectric { albedo, .. } => *albedo = clamped,
        RayTracingMaterial::Emissive { color, .. } => *color = clamped,
        RayTracingMaterial::Checkerboard { color_a, .. } => *color_a = clamped,
    }
}

/// Read roughness (`0.0..=1.0`).
pub fn material_roughness(mat: &RayTracingMaterial) -> f32 {
    match *mat {
        RayTracingMaterial::Metallic { roughness, .. }
        | RayTracingMaterial::Dielectric { roughness, .. }
        | RayTracingMaterial::Checkerboard { roughness, .. } => roughness,
        RayTracingMaterial::Diffuse { .. } => 1.0,
        RayTracingMaterial::Emissive { .. } => 0.0,
    }
}

/// Update roughness if applicable.
pub fn set_material_roughness(mat: &mut RayTracingMaterial, val: f32) {
    match mat {
        RayTracingMaterial::Metallic { roughness, .. }
        | RayTracingMaterial::Checkerboard { roughness, .. } => {
            *roughness = val.clamp(0.0, 1.0);
        }
        RayTracingMaterial::Dielectric { roughness, .. } => {
            *roughness = val.clamp(0.0, 0.4);
        }
        _ => {}
    }
}

/// Read dielectric index of refraction (default `1.5`).
pub fn material_ior(mat: &RayTracingMaterial) -> f32 {
    match *mat {
        RayTracingMaterial::Dielectric { ior, .. } => ior,
        _ => 1.5,
    }
}

/// Update dielectric IOR (`1.01..=2.6`).
pub fn set_material_ior(mat: &mut RayTracingMaterial, val: f32) {
    if let RayTracingMaterial::Dielectric { ior, .. } = mat {
        *ior = val.clamp(1.01, 2.6);
    }
}

/// Read emissive radiance multiplier.
pub fn material_emissive_intensity(mat: &RayTracingMaterial) -> f32 {
    match *mat {
        RayTracingMaterial::Emissive { intensity, .. } => intensity,
        _ => 0.0,
    }
}

/// Update emissive radiance multiplier.
pub fn set_material_emissive_intensity(mat: &mut RayTracingMaterial, val: f32) {
    if let RayTracingMaterial::Emissive { intensity, .. } = mat {
        *intensity = val.clamp(0.1, 30.0);
    }
}

/// One-click curated LookDev material library.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaterialPreset {
    StudioClay,
    MirrorChrome,
    BrushedSteel,
    Gold24K,
    PolishedCopper,
    ClearGlass,
    DiamondCrystal,
    EmeraldGlass,
    FrostedAcrylic,
    WarmSoftbox,
    NeonCyan,
    StudioFloor,
}

impl MaterialPreset {
    pub const ALL: [Self; 12] = [
        Self::StudioClay,
        Self::MirrorChrome,
        Self::BrushedSteel,
        Self::Gold24K,
        Self::PolishedCopper,
        Self::ClearGlass,
        Self::DiamondCrystal,
        Self::EmeraldGlass,
        Self::FrostedAcrylic,
        Self::WarmSoftbox,
        Self::NeonCyan,
        Self::StudioFloor,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::StudioClay => "Clay",
            Self::MirrorChrome => "Chrome",
            Self::BrushedSteel => "Steel",
            Self::Gold24K => "24K Gold",
            Self::PolishedCopper => "Copper",
            Self::ClearGlass => "Glass",
            Self::DiamondCrystal => "Diamond",
            Self::EmeraldGlass => "Emerald",
            Self::FrostedAcrylic => "Frosted",
            Self::WarmSoftbox => "Warm Light",
            Self::NeonCyan => "Neon Cyan",
            Self::StudioFloor => "Grid Floor",
        }
    }

    pub const fn material(self) -> RayTracingMaterial {
        match self {
            Self::StudioClay => RayTracingMaterial::Diffuse {
                albedo: [0.76, 0.74, 0.72],
            },
            Self::MirrorChrome => RayTracingMaterial::Metallic {
                albedo: [0.95, 0.96, 0.98],
                roughness: 0.015,
            },
            Self::BrushedSteel => RayTracingMaterial::Metallic {
                albedo: [0.78, 0.81, 0.85],
                roughness: 0.22,
            },
            Self::Gold24K => RayTracingMaterial::Metallic {
                albedo: [0.98, 0.78, 0.34],
                roughness: 0.08,
            },
            Self::PolishedCopper => RayTracingMaterial::Metallic {
                albedo: [0.95, 0.56, 0.42],
                roughness: 0.12,
            },
            Self::ClearGlass => RayTracingMaterial::Dielectric {
                albedo: [0.97, 0.99, 1.0],
                ior: 1.52,
                roughness: 0.0,
            },
            Self::DiamondCrystal => RayTracingMaterial::Dielectric {
                albedo: [0.96, 0.98, 1.0],
                ior: 2.42,
                roughness: 0.0,
            },
            Self::EmeraldGlass => RayTracingMaterial::Dielectric {
                albedo: [0.55, 0.96, 0.76],
                ior: 1.58,
                roughness: 0.03,
            },
            Self::FrostedAcrylic => RayTracingMaterial::Dielectric {
                albedo: [0.94, 0.96, 1.0],
                ior: 1.49,
                roughness: 0.18,
            },
            Self::WarmSoftbox => RayTracingMaterial::Emissive {
                color: [1.0, 0.93, 0.80],
                intensity: 10.0,
            },
            Self::NeonCyan => RayTracingMaterial::Emissive {
                color: [0.18, 0.88, 1.0],
                intensity: 9.0,
            },
            Self::StudioFloor => RayTracingMaterial::Checkerboard {
                color_a: [0.22, 0.24, 0.27],
                color_b: [0.15, 0.16, 0.19],
                scale: 1.0,
                roughness: 0.35,
            },
        }
    }
}

/// Curated studio environment and sun lighting rigs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LightingPreset {
    StudioSoftbox,
    GoldenHour,
    CrispDaylight,
    MidnightNeon,
    CornellWarm,
}

impl LightingPreset {
    pub const ALL: [Self; 5] = [
        Self::StudioSoftbox,
        Self::GoldenHour,
        Self::CrispDaylight,
        Self::MidnightNeon,
        Self::CornellWarm,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::StudioSoftbox => "Studio",
            Self::GoldenHour => "Golden Hr",
            Self::CrispDaylight => "Daylight",
            Self::MidnightNeon => "Midnight",
            Self::CornellWarm => "Dark Room",
        }
    }

    pub fn sky_rig(self) -> SkyRig {
        match self {
            Self::StudioSoftbox => SkyRig {
                top_color: [0.16, 0.20, 0.28],
                bottom_color: [0.46, 0.50, 0.56],
                ambient_intensity: 0.85,
                sun_elevation_deg: 48.0,
                sun_azimuth_deg: 38.0,
                sun_angular_radius: 0.08,
                sun_color: [1.0, 0.97, 0.92],
                sun_intensity: 2.6,
            },
            Self::GoldenHour => SkyRig {
                top_color: [0.12, 0.20, 0.45],
                bottom_color: [0.95, 0.54, 0.26],
                ambient_intensity: 0.72,
                sun_elevation_deg: 14.0,
                sun_azimuth_deg: 62.0,
                sun_angular_radius: 0.06,
                sun_color: [1.0, 0.72, 0.40],
                sun_intensity: 4.2,
            },
            Self::CrispDaylight => SkyRig {
                top_color: [0.16, 0.36, 0.78],
                bottom_color: [0.76, 0.86, 0.97],
                ambient_intensity: 0.95,
                sun_elevation_deg: 55.0,
                sun_azimuth_deg: 34.0,
                sun_angular_radius: 0.03,
                sun_color: [1.0, 0.96, 0.88],
                sun_intensity: 3.1,
            },
            Self::MidnightNeon => SkyRig {
                top_color: [0.02, 0.03, 0.08],
                bottom_color: [0.06, 0.09, 0.18],
                ambient_intensity: 0.35,
                sun_elevation_deg: 28.0,
                sun_azimuth_deg: -45.0,
                sun_angular_radius: 0.10,
                sun_color: [0.40, 0.65, 1.0],
                sun_intensity: 1.2,
            },
            Self::CornellWarm => SkyRig {
                top_color: [0.015, 0.016, 0.02],
                bottom_color: [0.02, 0.022, 0.026],
                ambient_intensity: 0.12,
                sun_elevation_deg: 60.0,
                sun_azimuth_deg: 20.0,
                sun_angular_radius: 0.04,
                sun_color: [1.0, 0.94, 0.84],
                sun_intensity: 0.0,
            },
        }
    }
}

/// Spherical parameterization of [`RayTracingSky`] for intuitive studio sliders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyRig {
    pub top_color: [f32; 3],
    pub bottom_color: [f32; 3],
    pub ambient_intensity: f32,
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
    pub sun_angular_radius: f32,
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
}

impl Default for SkyRig {
    fn default() -> Self {
        LightingPreset::CrispDaylight.sky_rig()
    }
}

impl SkyRig {
    pub fn from_ray_tracing_sky(sky: &RayTracingSky) -> Self {
        let d = sky.sun_direction;
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-5);
        let nx = d[0] / len;
        let ny = (d[1] / len).clamp(-1.0, 1.0);
        let nz = d[2] / len;
        let elev = ny.asin().to_degrees();
        let azim = nx.atan2(nz).to_degrees();
        Self {
            top_color: sky.top_color,
            bottom_color: sky.bottom_color,
            ambient_intensity: sky.ambient_intensity,
            sun_elevation_deg: elev,
            sun_azimuth_deg: azim,
            sun_angular_radius: sky.sun_angular_radius,
            sun_color: sky.sun_color,
            sun_intensity: sky.sun_intensity,
        }
    }

    pub fn to_ray_tracing_sky(&self) -> RayTracingSky {
        let elev = self.sun_elevation_deg.clamp(-10.0, 89.0).to_radians();
        let azim = self.sun_azimuth_deg.to_radians();
        let ce = elev.cos();
        RayTracingSky {
            top_color: self.top_color,
            bottom_color: self.bottom_color,
            ambient_intensity: self.ambient_intensity.clamp(0.0, 3.0),
            sun_direction: [ce * azim.sin(), elev.sin(), ce * azim.cos()],
            sun_angular_radius: self.sun_angular_radius.clamp(0.0, 0.35),
            sun_color: self.sun_color,
            sun_intensity: self.sun_intensity.clamp(0.0, 12.0),
        }
    }
}
