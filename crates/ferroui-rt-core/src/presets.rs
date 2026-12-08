//! Eight curated editable 3D studio scenes — including classic GI/LookDev benchmarks,
//! an Architectural Showroom, a 3D Modeler Sandbox, and a Live Real-Time Animated Ray Tracing scene.

use crate::camera::StudioCameraRig;
use crate::materials::{LightingPreset, MaterialPreset};
use crate::modeler::{MeshModifiers, PrimitiveSpec, Transform3D};
use crate::scene_doc::{LightNode, NodeAnimation, SceneDocument, SceneNode};
use progpu::ray_tracing::{RayTracingCamera, RayTracingMaterial, RayTracingPointLight};

/// Built-in curated studio scenes (every object & light is fully editable in the Outliner).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StudioPresetScene {
    ReflectiveSpheres,
    CornellBoxGi,
    RealtimeOrbitLights,
    ArchitecturalShowroom,
    GlassTorusGallery,
    PrismBlasShowcase,
    ShadowGridBenchmark,
    ModelerSandbox,
}

impl StudioPresetScene {
    pub const ALL: [Self; 8] = [
        Self::ReflectiveSpheres,
        Self::CornellBoxGi,
        Self::RealtimeOrbitLights,
        Self::ArchitecturalShowroom,
        Self::GlassTorusGallery,
        Self::PrismBlasShowcase,
        Self::ShadowGridBenchmark,
        Self::ModelerSandbox,
    ];

    pub const fn title(self) -> &'static str {
        match self {
            Self::ReflectiveSpheres => "Reflective Spheres",
            Self::CornellBoxGi => "Cornell Box GI",
            Self::RealtimeOrbitLights => "Real-Time Orbit Lights",
            Self::ArchitecturalShowroom => "Architectural Showroom",
            Self::GlassTorusGallery => "Glass & Torus Gallery",
            Self::PrismBlasShowcase => "Prism & BLAS Showcase",
            Self::ShadowGridBenchmark => "Instanced Shadow Grid",
            Self::ModelerSandbox => "3D Modeler Sandbox",
        }
    }

    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::ReflectiveSpheres => "Chrome, gold, copper & crystal glass on sun-lit checker",
            Self::CornellBoxGi => "Closed diffuse GI room, area light, mirror & glass orbs",
            Self::RealtimeOrbitLights => "Live animated RGB emissive orbs & moving reflections",
            Self::ArchitecturalShowroom => "Beveled pedestals, glass divider & metallic sculpture",
            Self::GlassTorusGallery => "Refractive crystal torus, studio rim light & caustics",
            Self::PrismBlasShowcase => "Multi-instance transforms, emissive towers & metals",
            Self::ShadowGridBenchmark => "25 instanced primitives for BVH / BLAS stress tests",
            Self::ModelerSandbox => "Clean studio stage ready for sculpting & modifiers",
        }
    }

    pub const fn defaults_to_realtime_animation(self) -> bool {
        matches!(self, Self::RealtimeOrbitLights)
    }
}

/// Build a fully editable [`SceneDocument`] for the requested preset.
pub fn build_studio_preset(preset: StudioPresetScene) -> SceneDocument {
    match preset {
        StudioPresetScene::ReflectiveSpheres => build_reflective_spheres(),
        StudioPresetScene::CornellBoxGi => build_cornell_box(),
        StudioPresetScene::RealtimeOrbitLights => build_realtime_orbit_lights(),
        StudioPresetScene::ArchitecturalShowroom => build_architectural_showroom(),
        StudioPresetScene::GlassTorusGallery => build_glass_torus_gallery(),
        StudioPresetScene::PrismBlasShowcase => build_prism_showcase(),
        StudioPresetScene::ShadowGridBenchmark => build_shadow_grid(),
        StudioPresetScene::ModelerSandbox => build_modeler_sandbox(),
    }
}

fn push_node(
    doc: &mut SceneDocument,
    name: &str,
    primitive: PrimitiveSpec,
    transform: Transform3D,
    material: RayTracingMaterial,
    locked: bool,
    animation: NodeAnimation,
) -> u32 {
    let id = doc.alloc_id();
    doc.nodes.push(SceneNode {
        id,
        name: name.to_owned(),
        visible: true,
        locked,
        primitive,
        custom_mesh: None,
        transform,
        modifiers: MeshModifiers::default(),
        material,
        animation,
    });
    id
}

fn push_light(
    doc: &mut SceneDocument,
    name: &str,
    light: RayTracingPointLight,
    orbit_radius: f32,
    orbit_speed: f32,
    orbit_phase: f32,
) {
    let id = doc.alloc_id();
    let base_y = light.position[1];
    doc.lights.push(LightNode {
        id,
        name: name.to_owned(),
        visible: true,
        light,
        orbit_radius,
        orbit_speed,
        orbit_phase,
        base_y,
    });
}

fn build_reflective_spheres() -> SceneDocument {
    let mut doc = SceneDocument::new("Reflective Spheres");
    doc.sky = LightingPreset::CrispDaylight.sky_rig();
    doc.default_camera = StudioCameraRig::from_camera(&RayTracingCamera {
        origin: [0.0, 2.0, 6.2],
        target: [0.0, 0.9, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_degrees: 44.0,
        aperture: 0.0,
        focus_distance: 6.2,
    });

    push_node(
        &mut doc,
        "CheckerFloor",
        PrimitiveSpec::Plane {
            width: 36.0,
            depth: 36.0,
        },
        Transform3D::from_translation(0.0, 0.0, 0.0),
        RayTracingMaterial::Checkerboard {
            color_a: [0.90, 0.92, 0.95],
            color_b: [0.36, 0.45, 0.62],
            scale: 1.0,
            roughness: 0.18,
        },
        true,
        NodeAnimation::Static,
    );

    let hero = push_node(
        &mut doc,
        "ChromeHeroSphere",
        PrimitiveSpec::Sphere {
            radius: 1.15,
            segments: 32,
            rings: 20,
        },
        Transform3D::from_translation(0.0, 1.15, 0.0),
        MaterialPreset::MirrorChrome.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "GoldSphere",
        PrimitiveSpec::Sphere {
            radius: 0.72,
            segments: 28,
            rings: 18,
        },
        Transform3D::from_translation(-1.95, 0.72, 0.35),
        MaterialPreset::Gold24K.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "CrystalGlassSphere",
        PrimitiveSpec::Sphere {
            radius: 0.85,
            segments: 32,
            rings: 20,
        },
        Transform3D::from_translation(1.85, 0.85, 0.45),
        MaterialPreset::ClearGlass.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "CopperSphere",
        PrimitiveSpec::Sphere {
            radius: 0.44,
            segments: 24,
            rings: 16,
        },
        Transform3D::from_translation(-1.15, 0.44, 1.55),
        MaterialPreset::PolishedCopper.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "CobaltClaySphere",
        PrimitiveSpec::Sphere {
            radius: 0.45,
            segments: 24,
            rings: 16,
        },
        Transform3D::from_translation(0.52, 0.45, 1.72),
        RayTracingMaterial::Diffuse {
            albedo: [0.22, 0.56, 0.94],
        },
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "KeySunOrb",
        PrimitiveSpec::Sphere {
            radius: 0.34,
            segments: 20,
            rings: 14,
        },
        Transform3D::from_translation(0.15, 2.75, -0.45),
        MaterialPreset::WarmSoftbox.material(),
        false,
        NodeAnimation::Static,
    );

    push_light(
        &mut doc,
        "StudioKeyLight",
        RayTracingPointLight {
            position: [0.15, 2.75, -0.45],
            radius: 0.35,
            color: [1.0, 0.96, 0.90],
            intensity: 18.0,
        },
        0.0,
        0.0,
        0.0,
    );
    doc.selected_node = Some(hero);
    doc
}

fn build_cornell_box() -> SceneDocument {
    let mut doc = SceneDocument::new("Cornell Box GI");
    doc.sky = LightingPreset::CornellWarm.sky_rig();
    doc.default_camera = StudioCameraRig::from_camera(&RayTracingCamera {
        origin: [0.0, 1.85, 5.95],
        target: [0.0, 1.75, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_degrees: 42.0,
        aperture: 0.0,
        focus_distance: 5.95,
    });

    let white = RayTracingMaterial::Diffuse {
        albedo: [0.78, 0.77, 0.74],
    };
    let red = RayTracingMaterial::Diffuse {
        albedo: [0.74, 0.14, 0.12],
    };
    let green = RayTracingMaterial::Diffuse {
        albedo: [0.14, 0.62, 0.22],
    };

    // Room shell (locked so clicking selects interior objects cleanly)
    push_node(
        &mut doc,
        "Floor",
        PrimitiveSpec::Cube {
            width: 4.0,
            height: 0.12,
            depth: 4.0,
        },
        Transform3D::from_translation(0.0, -0.06, 0.0),
        white,
        true,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "Ceiling",
        PrimitiveSpec::Cube {
            width: 4.0,
            height: 0.12,
            depth: 4.0,
        },
        Transform3D::from_translation(0.0, 3.66, 0.0),
        white,
        true,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "BackWall",
        PrimitiveSpec::Cube {
            width: 4.0,
            height: 3.6,
            depth: 0.12,
        },
        Transform3D::from_translation(0.0, 1.8, -2.06),
        white,
        true,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "LeftRedWall",
        PrimitiveSpec::Cube {
            width: 0.12,
            height: 3.6,
            depth: 4.0,
        },
        Transform3D::from_translation(-2.06, 1.8, 0.0),
        red,
        true,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "RightGreenWall",
        PrimitiveSpec::Cube {
            width: 0.12,
            height: 3.6,
            depth: 4.0,
        },
        Transform3D::from_translation(2.06, 1.8, 0.0),
        green,
        true,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "CeilingLightPanel",
        PrimitiveSpec::Cube {
            width: 1.4,
            height: 0.06,
            depth: 1.2,
        },
        Transform3D::from_translation(0.0, 3.56, -0.1),
        RayTracingMaterial::Emissive {
            color: [1.0, 0.94, 0.84],
            intensity: 14.0,
        },
        false,
        NodeAnimation::Static,
    );

    // Tall pedestal + chrome orb
    push_node(
        &mut doc,
        "TallPedestal",
        PrimitiveSpec::Cube {
            width: 1.05,
            height: 1.75,
            depth: 1.05,
        },
        Transform3D {
            translation: [-0.72, 0.875, -0.58],
            rotation_deg: [0.0, 22.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        white,
        false,
        NodeAnimation::Static,
    );
    let hero = push_node(
        &mut doc,
        "ChromeOrb",
        PrimitiveSpec::Sphere {
            radius: 0.52,
            segments: 28,
            rings: 18,
        },
        Transform3D::from_translation(-0.72, 2.27, -0.58),
        MaterialPreset::MirrorChrome.material(),
        false,
        NodeAnimation::Static,
    );

    // Short gold pedestal + glass orb
    push_node(
        &mut doc,
        "ShortPedestal",
        PrimitiveSpec::Cube {
            width: 1.05,
            height: 0.92,
            depth: 1.05,
        },
        Transform3D {
            translation: [0.78, 0.46, 0.45],
            rotation_deg: [0.0, -18.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        RayTracingMaterial::Diffuse {
            albedo: [0.85, 0.72, 0.56],
        },
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "GlassOrb",
        PrimitiveSpec::Sphere {
            radius: 0.58,
            segments: 28,
            rings: 18,
        },
        Transform3D::from_translation(0.78, 1.50, 0.45),
        MaterialPreset::ClearGlass.material(),
        false,
        NodeAnimation::Static,
    );

    push_light(
        &mut doc,
        "CeilingAreaLight",
        RayTracingPointLight {
            position: [0.0, 3.42, -0.1],
            radius: 0.45,
            color: [1.0, 0.94, 0.84],
            intensity: 20.0,
        },
        0.0,
        0.0,
        0.0,
    );
    doc.selected_node = Some(hero);
    doc
}

fn build_realtime_orbit_lights() -> SceneDocument {
    let mut doc = SceneDocument::new("Real-Time Orbit Lights");
    doc.sky = LightingPreset::MidnightNeon.sky_rig();
    doc.default_camera = StudioCameraRig::from_camera(&RayTracingCamera {
        origin: [0.0, 2.6, 6.4],
        target: [0.0, 1.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_degrees: 45.0,
        aperture: 0.0,
        focus_distance: 6.4,
    });

    push_node(
        &mut doc,
        "GlossyDarkFloor",
        PrimitiveSpec::Plane {
            width: 28.0,
            depth: 28.0,
        },
        Transform3D::from_translation(0.0, 0.0, 0.0),
        RayTracingMaterial::Metallic {
            albedo: [0.18, 0.21, 0.26],
            roughness: 0.14,
        },
        true,
        NodeAnimation::Static,
    );

    let hero = push_node(
        &mut doc,
        "SpinningChromeTorus",
        PrimitiveSpec::Torus {
            major_radius: 0.95,
            minor_radius: 0.28,
            major_segments: 32,
            minor_segments: 18,
        },
        Transform3D {
            translation: [0.0, 1.35, 0.0],
            rotation_deg: [28.0, 0.0, 12.0],
            scale: [1.0, 1.0, 1.0],
        },
        MaterialPreset::MirrorChrome.material(),
        false,
        NodeAnimation::SpinY {
            speed_deg_per_sec: 42.0,
        },
    );

    push_node(
        &mut doc,
        "HoverCrystalCore",
        PrimitiveSpec::Sphere {
            radius: 0.45,
            segments: 24,
            rings: 16,
        },
        Transform3D::from_translation(0.0, 1.35, 0.0),
        MaterialPreset::DiamondCrystal.material(),
        false,
        NodeAnimation::HoverY {
            base_y: 1.35,
            amplitude: 0.22,
            speed: 2.2,
            phase: 0.0,
        },
    );

    // Three orbiting emissive light spheres + matching real-time point lights
    let orbs = [
        ("CyanLightOrb", [0.12, 0.85, 1.0], 0.0f32),
        ("MagentaLightOrb", [1.0, 0.22, 0.72], 2.094f32),
        ("AmberLightOrb", [1.0, 0.72, 0.16], 4.188f32),
    ];
    for (name, color, phase) in orbs {
        let r = 2.45;
        let y = 1.65;
        push_node(
            &mut doc,
            name,
            PrimitiveSpec::Sphere {
                radius: 0.22,
                segments: 18,
                rings: 12,
            },
            Transform3D::from_translation(r * phase.cos(), y, r * phase.sin()),
            RayTracingMaterial::Emissive {
                color,
                intensity: 12.0,
            },
            false,
            NodeAnimation::OrbitY {
                radius: r,
                y,
                speed: 1.15,
                phase,
            },
        );
        push_light(
            &mut doc,
            name,
            RayTracingPointLight {
                position: [r * phase.cos(), y, r * phase.sin()],
                radius: 0.22,
                color,
                intensity: 16.0,
            },
            r,
            1.15,
            phase,
        );
    }

    // Surrounding brushed pillars catching dynamic colored shadows
    for i in 0..4 {
        let a = (i as f32) * std::f32::consts::FRAC_PI_2 + 0.4;
        push_node(
            &mut doc,
            &format!("Pillar_{}", i + 1),
            PrimitiveSpec::Cylinder {
                radius: 0.28,
                height: 1.9,
                segments: 20,
            },
            Transform3D::from_translation(3.2 * a.cos(), 0.95, 3.2 * a.sin()),
            MaterialPreset::BrushedSteel.material(),
            false,
            NodeAnimation::Static,
        );
    }

    doc.selected_node = Some(hero);
    doc
}

fn build_architectural_showroom() -> SceneDocument {
    let mut doc = SceneDocument::new("Architectural Showroom");
    doc.sky = LightingPreset::StudioSoftbox.sky_rig();
    doc.default_camera = StudioCameraRig::from_camera(&RayTracingCamera {
        origin: [3.2, 2.35, 6.2],
        target: [0.0, 1.05, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_degrees: 40.0,
        aperture: 0.03,
        focus_distance: 7.0,
    });

    push_node(
        &mut doc,
        "StudioFloor",
        PrimitiveSpec::Plane {
            width: 30.0,
            depth: 30.0,
        },
        Transform3D::from_translation(0.0, 0.0, 0.0),
        MaterialPreset::StudioFloor.material(),
        true,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "BevelPlinth",
        PrimitiveSpec::BeveledBlock {
            width: 2.2,
            height: 0.55,
            depth: 2.2,
            bevel: 0.1,
        },
        Transform3D::from_translation(0.0, 0.275, 0.0),
        RayTracingMaterial::Diffuse {
            albedo: [0.20, 0.22, 0.26],
        },
        false,
        NodeAnimation::Static,
    );
    let hero = push_node(
        &mut doc,
        "TwistedGoldSculpture",
        PrimitiveSpec::Prism {
            sides: 5,
            radius: 0.58,
            height: 1.85,
        },
        Transform3D::from_translation(0.0, 1.48, 0.0),
        MaterialPreset::Gold24K.material(),
        false,
        NodeAnimation::Static,
    );
    if let Some(node) = doc.nodes.last_mut() {
        node.modifiers = MeshModifiers {
            subdivisions: 1,
            twist_deg: 110.0,
            taper: 0.25,
            extrude_y: 1.0,
            smooth_shading: true,
        };
    }

    push_node(
        &mut doc,
        "GlassPartition",
        PrimitiveSpec::Cube {
            width: 3.8,
            height: 2.5,
            depth: 0.12,
        },
        Transform3D {
            translation: [-1.4, 1.25, -1.65],
            rotation_deg: [0.0, 16.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        MaterialPreset::ClearGlass.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "AccentCapsule",
        PrimitiveSpec::Capsule {
            radius: 0.34,
            height: 0.9,
            segments: 24,
        },
        Transform3D::from_translation(1.95, 0.79, 0.55),
        MaterialPreset::PolishedCopper.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "RimLightStrip",
        PrimitiveSpec::Cube {
            width: 0.22,
            height: 2.4,
            depth: 0.22,
        },
        Transform3D::from_translation(-2.9, 1.2, -0.8),
        MaterialPreset::NeonCyan.material(),
        false,
        NodeAnimation::Static,
    );
    push_light(
        &mut doc,
        "ShowroomKey",
        RayTracingPointLight {
            position: [3.2, 4.4, 2.6],
            radius: 0.65,
            color: [1.0, 0.96, 0.90],
            intensity: 24.0,
        },
        0.0,
        0.0,
        0.0,
    );
    push_light(
        &mut doc,
        "ShowroomCyanRim",
        RayTracingPointLight {
            position: [-2.8, 2.2, -0.8],
            radius: 0.35,
            color: [0.22, 0.85, 1.0],
            intensity: 14.0,
        },
        0.0,
        0.0,
        0.0,
    );

    doc.selected_node = Some(hero);
    doc
}

fn build_glass_torus_gallery() -> SceneDocument {
    let mut doc = SceneDocument::new("Glass & Torus Gallery");
    doc.sky = LightingPreset::GoldenHour.sky_rig();
    doc.default_camera = StudioCameraRig::from_camera(&RayTracingCamera {
        origin: [0.0, 2.1, 5.5],
        target: [0.0, 1.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_degrees: 42.0,
        aperture: 0.02,
        focus_distance: 5.5,
    });

    push_node(
        &mut doc,
        "GalleryFloor",
        PrimitiveSpec::Plane {
            width: 28.0,
            depth: 28.0,
        },
        Transform3D::from_translation(0.0, 0.0, 0.0),
        MaterialPreset::StudioFloor.material(),
        true,
        NodeAnimation::Static,
    );
    let hero = push_node(
        &mut doc,
        "CrystalTorus",
        PrimitiveSpec::Torus {
            major_radius: 0.92,
            minor_radius: 0.30,
            major_segments: 36,
            minor_segments: 20,
        },
        Transform3D {
            translation: [0.0, 1.22, 0.0],
            rotation_deg: [62.0, 18.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        MaterialPreset::ClearGlass.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "EmeraldSphere",
        PrimitiveSpec::Sphere {
            radius: 0.56,
            segments: 28,
            rings: 18,
        },
        Transform3D::from_translation(-1.65, 0.56, 0.55),
        MaterialPreset::EmeraldGlass.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "DiamondSphere",
        PrimitiveSpec::Sphere {
            radius: 0.52,
            segments: 28,
            rings: 18,
        },
        Transform3D::from_translation(1.65, 0.52, 0.45),
        MaterialPreset::DiamondCrystal.material(),
        false,
        NodeAnimation::Static,
    );
    push_light(
        &mut doc,
        "WarmRimLight",
        RayTracingPointLight {
            position: [-2.4, 3.6, 2.2],
            radius: 0.45,
            color: [1.0, 0.86, 0.66],
            intensity: 20.0,
        },
        0.0,
        0.0,
        0.0,
    );
    doc.selected_node = Some(hero);
    doc
}

fn build_prism_showcase() -> SceneDocument {
    let mut doc = SceneDocument::new("Prism & BLAS Showcase");
    doc.sky = LightingPreset::StudioSoftbox.sky_rig();
    doc.default_camera = StudioCameraRig::from_camera(&RayTracingCamera {
        origin: [2.8, 2.4, 5.8],
        target: [0.0, 1.0, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_degrees: 44.0,
        aperture: 0.0,
        focus_distance: 6.4,
    });

    push_node(
        &mut doc,
        "StageFloor",
        PrimitiveSpec::Plane {
            width: 30.0,
            depth: 30.0,
        },
        Transform3D::from_translation(0.0, 0.0, 0.0),
        MaterialPreset::StudioFloor.material(),
        true,
        NodeAnimation::Static,
    );
    let hero = push_node(
        &mut doc,
        "CrystalHexPrism",
        PrimitiveSpec::Prism {
            sides: 6,
            radius: 0.72,
            height: 2.0,
        },
        Transform3D {
            translation: [0.0, 1.0, 0.0],
            rotation_deg: [0.0, 24.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        MaterialPreset::ClearGlass.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "GoldCone",
        PrimitiveSpec::Cone {
            radius: 0.62,
            height: 1.5,
            segments: 28,
        },
        Transform3D::from_translation(-1.7, 0.75, 0.4),
        MaterialPreset::Gold24K.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "ChromeCylinder",
        PrimitiveSpec::Cylinder {
            radius: 0.48,
            height: 1.65,
            segments: 28,
        },
        Transform3D::from_translation(1.75, 0.825, -0.25),
        MaterialPreset::MirrorChrome.material(),
        false,
        NodeAnimation::Static,
    );
    push_node(
        &mut doc,
        "EmissiveBeacon",
        PrimitiveSpec::Sphere {
            radius: 0.28,
            segments: 20,
            rings: 14,
        },
        Transform3D::from_translation(0.0, 2.45, 0.0),
        MaterialPreset::WarmSoftbox.material(),
        false,
        NodeAnimation::Static,
    );
    push_light(
        &mut doc,
        "TopKey",
        RayTracingPointLight {
            position: [0.0, 3.2, 0.0],
            radius: 0.35,
            color: [1.0, 0.95, 0.86],
            intensity: 18.0,
        },
        0.0,
        0.0,
        0.0,
    );
    doc.selected_node = Some(hero);
    doc
}

fn build_shadow_grid() -> SceneDocument {
    let mut doc = SceneDocument::new("Instanced Shadow Grid");
    doc.sky = LightingPreset::CrispDaylight.sky_rig();
    doc.default_camera = StudioCameraRig::from_camera(&RayTracingCamera {
        origin: [4.8, 4.4, 6.8],
        target: [0.0, 0.6, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_degrees: 45.0,
        aperture: 0.0,
        focus_distance: 8.5,
    });

    push_node(
        &mut doc,
        "BenchFloor",
        PrimitiveSpec::Plane {
            width: 36.0,
            depth: 36.0,
        },
        Transform3D::from_translation(0.0, 0.0, 0.0),
        MaterialPreset::StudioFloor.material(),
        true,
        NodeAnimation::Static,
    );

    let mats = [
        MaterialPreset::MirrorChrome.material(),
        MaterialPreset::Gold24K.material(),
        MaterialPreset::PolishedCopper.material(),
        MaterialPreset::ClearGlass.material(),
        MaterialPreset::StudioClay.material(),
    ];
    let mut first_id = None;
    for gx in 0..5 {
        for gz in 0..5 {
            let x = (gx as f32 - 2.0) * 1.35;
            let z = (gz as f32 - 2.0) * 1.35;
            let idx = gx * 5 + gz;
            let spec = match idx % 3 {
                0 => PrimitiveSpec::Sphere {
                    radius: 0.38,
                    segments: 18,
                    rings: 12,
                },
                1 => PrimitiveSpec::Cube {
                    width: 0.68,
                    height: 0.72 + (idx % 4) as f32 * 0.22,
                    depth: 0.68,
                },
                _ => PrimitiveSpec::Cylinder {
                    radius: 0.32,
                    height: 0.95 + (idx % 3) as f32 * 0.25,
                    segments: 16,
                },
            };
            let h = match spec {
                PrimitiveSpec::Sphere { radius, .. } => radius,
                PrimitiveSpec::Cube { height, .. } | PrimitiveSpec::Cylinder { height, .. } => {
                    height * 0.5
                }
                _ => 0.4,
            };
            let id = push_node(
                &mut doc,
                &format!("Grid_{gx}_{gz}"),
                spec,
                Transform3D {
                    translation: [x, h, z],
                    rotation_deg: [0.0, (idx as f32) * 15.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                },
                mats[idx % mats.len()],
                false,
                NodeAnimation::Static,
            );
            if first_id.is_none() {
                first_id = Some(id);
            }
        }
    }
    push_light(
        &mut doc,
        "OverheadSun",
        RayTracingPointLight {
            position: [3.6, 5.4, 2.8],
            radius: 0.4,
            color: [1.0, 0.96, 0.9],
            intensity: 28.0,
        },
        0.0,
        0.0,
        0.0,
    );
    doc.selected_node = first_id;
    doc
}

fn build_modeler_sandbox() -> SceneDocument {
    let mut doc = SceneDocument::new("3D Modeler Sandbox");
    doc.sky = LightingPreset::StudioSoftbox.sky_rig();
    doc.default_camera = StudioCameraRig::from_camera(&RayTracingCamera {
        origin: [3.2, 2.4, 4.6],
        target: [0.0, 0.75, 0.0],
        up: [0.0, 1.0, 0.0],
        fov_y_degrees: 42.0,
        aperture: 0.0,
        focus_distance: 5.8,
    });

    push_node(
        &mut doc,
        "GridFloor",
        PrimitiveSpec::Plane {
            width: 32.0,
            depth: 32.0,
        },
        Transform3D::from_translation(0.0, 0.0, 0.0),
        MaterialPreset::StudioFloor.material(),
        true,
        NodeAnimation::Static,
    );
    let hero = push_node(
        &mut doc,
        "StarterBevelCube",
        PrimitiveSpec::default_beveled_block(),
        Transform3D::from_translation(0.0, 0.45, 0.0),
        MaterialPreset::BrushedSteel.material(),
        false,
        NodeAnimation::Static,
    );
    push_light(
        &mut doc,
        "KeyLight",
        RayTracingPointLight {
            position: [3.0, 4.2, 3.0],
            radius: 0.5,
            color: [1.0, 0.97, 0.92],
            intensity: 22.0,
        },
        0.0,
        0.0,
        0.0,
    );
    doc.selected_node = Some(hero);
    doc
}

#[cfg(test)]
mod tests {
    use super::*;
    use progpu::ray_tracing::RayTracingSceneBuffers;

    #[test]
    fn all_eight_studio_presets_compile_valid_bvh_scenes() {
        for preset in StudioPresetScene::ALL {
            let doc = build_studio_preset(preset);
            let scene = doc.compile_to_progpu(doc.default_camera.to_camera());
            assert!(
                !scene.instances.is_empty(),
                "{} has no instances",
                preset.title()
            );
            let buffers = RayTracingSceneBuffers::from_scene(&scene);
            assert!(
                !buffers.bvh_nodes.is_empty(),
                "{} produced empty BVH",
                preset.title()
            );
            assert!(
                !buffers.hw_triangles.is_empty(),
                "{} produced zero triangles",
                preset.title()
            );
        }
    }
}
