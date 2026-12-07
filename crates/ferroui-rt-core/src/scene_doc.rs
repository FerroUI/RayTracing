//! Editable 3D studio scene document with scene hierarchy (Outliner nodes), point/area lights,
//! sky environment, undo/redo command history, exact Möller–Trumbore ray picking, real-time
//! animation playback, and compilation into [`progpu::ray_tracing::RayTracingScene`].

use crate::camera::StudioCameraRig;
use crate::materials::{MaterialPreset, SkyRig};
use crate::modeler::{MeshModifiers, PrimitiveSpec, Transform3D, build_primitive_mesh, cross3};
use progpu::ray_tracing::{
    RayTracingCamera, RayTracingInstance, RayTracingMaterial, RayTracingMesh, RayTracingPointLight,
    RayTracingScene,
};

/// Stable identifier for a scene object or light in a [`SceneDocument`].
pub type NodeId = u32;

/// Optional real-time animation behavior attached to a [`SceneNode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NodeAnimation {
    Static,
    SpinY {
        speed_deg_per_sec: f32,
    },
    HoverY {
        base_y: f32,
        amplitude: f32,
        speed: f32,
        phase: f32,
    },
    OrbitY {
        radius: f32,
        y: f32,
        speed: f32,
        phase: f32,
    },
}

/// An editable 3D geometry object in the studio scene graph.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneNode {
    pub id: NodeId,
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub primitive: PrimitiveSpec,
    pub transform: Transform3D,
    pub modifiers: MeshModifiers,
    pub material: RayTracingMaterial,
    pub animation: NodeAnimation,
}

impl SceneNode {
    /// Estimate world-space bounding sphere `(center, radius)` for framing (`F`).
    pub fn world_bounding_sphere(&self) -> ([f32; 3], f32) {
        let local_r = match self.primitive {
            PrimitiveSpec::Cube {
                width,
                height,
                depth,
            }
            | PrimitiveSpec::BeveledBlock {
                width,
                height,
                depth,
                ..
            } => 0.5 * (width * width + height * height + depth * depth).sqrt(),
            PrimitiveSpec::Sphere { radius, .. } => radius,
            PrimitiveSpec::Cylinder { radius, height, .. }
            | PrimitiveSpec::Cone { radius, height, .. }
            | PrimitiveSpec::Prism { radius, height, .. } => {
                (radius * radius + 0.25 * height * height).sqrt()
            }
            PrimitiveSpec::Torus {
                major_radius,
                minor_radius,
                ..
            } => major_radius + minor_radius,
            PrimitiveSpec::Plane { width, depth } => 0.5 * (width * width + depth * depth).sqrt(),
            PrimitiveSpec::Capsule { radius, height, .. } => radius + 0.5 * height,
        };
        let max_s = self.transform.scale[0]
            .abs()
            .max(self.transform.scale[1].abs() * self.modifiers.extrude_y)
            .max(self.transform.scale[2].abs());
        (self.transform.translation, (local_r * max_s).max(0.25))
    }

    /// Estimate local half-height along Y so "Drop to Ground" places the base cleanly at `y = 0`.
    pub fn world_half_height(&self) -> f32 {
        let base_h = match self.primitive {
            PrimitiveSpec::Cube { height, .. }
            | PrimitiveSpec::BeveledBlock { height, .. }
            | PrimitiveSpec::Cylinder { height, .. }
            | PrimitiveSpec::Cone { height, .. }
            | PrimitiveSpec::Prism { height, .. } => height * 0.5,
            PrimitiveSpec::Sphere { radius, .. } => radius,
            PrimitiveSpec::Torus { minor_radius, .. } => minor_radius,
            PrimitiveSpec::Plane { .. } => 0.0,
            PrimitiveSpec::Capsule { radius, height, .. } => height * 0.5 + radius,
        };
        base_h * self.modifiers.extrude_y * self.transform.scale[1].abs()
    }

    /// Triangle count of this node's parametric mesh after modifiers.
    pub fn triangle_count(&self) -> usize {
        build_primitive_mesh(self.primitive, self.modifiers)
            .indices
            .len()
            / 3
    }
}

/// An editable point / spherical area light in the scene.
#[derive(Clone, Debug, PartialEq)]
pub struct LightNode {
    pub id: NodeId,
    pub name: String,
    pub visible: bool,
    pub light: RayTracingPointLight,
    pub orbit_radius: f32,
    pub orbit_speed: f32,
    pub orbit_phase: f32,
    pub base_y: f32,
}

/// Exact world-space ray hit returned by [`SceneDocument::pick_ray`].
#[derive(Clone, Copy, Debug)]
pub struct PickHit {
    pub node_id: NodeId,
    pub distance: f32,
    pub hit_point: [f32; 3],
}

#[derive(Clone, Debug)]
struct DocumentSnapshot {
    nodes: Vec<SceneNode>,
    lights: Vec<LightNode>,
    sky: SkyRig,
    selected_node: Option<NodeId>,
}

/// Complete editable 3D scene with Outliner hierarchy, lights, sky, and undo/redo history.
#[derive(Clone, Debug)]
pub struct SceneDocument {
    pub title: String,
    pub nodes: Vec<SceneNode>,
    pub lights: Vec<LightNode>,
    pub sky: SkyRig,
    pub default_camera: StudioCameraRig,
    pub selected_node: Option<NodeId>,
    pub next_id: NodeId,
    pub animation_time: f32,
    undo_stack: Vec<DocumentSnapshot>,
    redo_stack: Vec<DocumentSnapshot>,
}

impl Default for SceneDocument {
    fn default() -> Self {
        Self::new("Untitled Scene")
    }
}

impl SceneDocument {
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            nodes: Vec::new(),
            lights: Vec::new(),
            sky: SkyRig::default(),
            default_camera: StudioCameraRig::default(),
            selected_node: None,
            next_id: 1,
            animation_time: 0.0,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    pub fn alloc_id(&mut self) -> NodeId {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    /// Push a snapshot onto the undo stack (capped at 64 entries) before a mutating edit.
    pub fn push_undo(&mut self) {
        const MAX_UNDO: usize = 64;
        if self.undo_stack.len() >= MAX_UNDO {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(DocumentSnapshot {
            nodes: self.nodes.clone(),
            lights: self.lights.clone(),
            sky: self.sky,
            selected_node: self.selected_node,
        });
        self.redo_stack.clear();
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack.push(DocumentSnapshot {
            nodes: self.nodes.clone(),
            lights: self.lights.clone(),
            sky: self.sky,
            selected_node: self.selected_node,
        });
        self.nodes = prev.nodes;
        self.lights = prev.lights;
        self.sky = prev.sky;
        self.selected_node = prev.selected_node;
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        self.undo_stack.push(DocumentSnapshot {
            nodes: self.nodes.clone(),
            lights: self.lights.clone(),
            sky: self.sky,
            selected_node: self.selected_node,
        });
        self.nodes = next.nodes;
        self.lights = next.lights;
        self.sky = next.sky;
        self.selected_node = next.selected_node;
        true
    }

    pub fn selected_node(&self) -> Option<&SceneNode> {
        let id = self.selected_node?;
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn selected_node_mut(&mut self) -> Option<&mut SceneNode> {
        let id = self.selected_node?;
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    pub fn select_node(&mut self, id: NodeId) {
        if self.nodes.iter().any(|n| n.id == id) {
            self.selected_node = Some(id);
        }
    }

    pub fn toggle_visibility(&mut self, id: NodeId) {
        if let Some(n) = self.nodes.iter_mut().find(|n| n.id == id) {
            n.visible = !n.visible;
        }
    }

    pub fn toggle_light_visibility(&mut self, id: NodeId) {
        if let Some(l) = self.lights.iter_mut().find(|l| l.id == id) {
            l.visible = !l.visible;
        }
    }

    /// Add a new parametric primitive at an unoccupied offset, select it, and return its ID.
    pub fn add_primitive(&mut self, spec: PrimitiveSpec, preset: MaterialPreset) -> NodeId {
        self.push_undo();
        let id = self.alloc_id();
        let count = self.nodes.len() as f32;
        let angle = count * 1.15;
        let ring = if count < 1.0 { 0.0 } else { 1.35 };
        let mut node = SceneNode {
            id,
            name: format!("{}_{:02}", spec.kind_name(), id),
            visible: true,
            locked: false,
            primitive: spec,
            transform: Transform3D::from_translation(ring * angle.cos(), 0.5, ring * angle.sin()),
            modifiers: MeshModifiers::default(),
            material: preset.material(),
            animation: NodeAnimation::Static,
        };
        node.transform.translation[1] = node.world_half_height();
        self.nodes.push(node);
        self.selected_node = Some(id);
        id
    }

    /// Add a new spherical area light above the workspace.
    pub fn add_light(&mut self) -> NodeId {
        self.push_undo();
        let id = self.alloc_id();
        let idx = self.lights.len() as f32;
        let a = idx * 1.4;
        self.lights.push(LightNode {
            id,
            name: format!("AreaLight_{:02}", id),
            visible: true,
            light: RayTracingPointLight {
                position: [2.5 * a.cos(), 3.8, 2.5 * a.sin()],
                radius: 0.35,
                color: [1.0, 0.94, 0.86],
                intensity: 16.0,
            },
            orbit_radius: 0.0,
            orbit_speed: 0.0,
            orbit_phase: a,
            base_y: 3.8,
        });
        id
    }

    /// Duplicate the currently selected object (`Ctrl+D`), offset slightly along +X.
    pub fn duplicate_selected(&mut self) -> Option<NodeId> {
        let src = self.selected_node()?.clone();
        self.push_undo();
        let id = self.alloc_id();
        let mut copy = src;
        copy.id = id;
        copy.name = format!("{}_Copy", copy.name);
        copy.locked = false;
        copy.transform.translation[0] += 1.1;
        self.nodes.push(copy);
        self.selected_node = Some(id);
        Some(id)
    }

    /// Delete the currently selected unlocked object (`Delete`).
    pub fn delete_selected(&mut self) -> bool {
        let Some(id) = self.selected_node else {
            return false;
        };
        if let Some(pos) = self.nodes.iter().position(|n| n.id == id && !n.locked) {
            self.push_undo();
            self.nodes.remove(pos);
            self.selected_node = self.nodes.iter().find(|n| !n.locked).map(|n| n.id);
            return true;
        }
        false
    }

    /// Drop the selected object cleanly onto the `Y = 0` ground plane.
    pub fn drop_selected_to_ground(&mut self) -> bool {
        if self.selected_node.is_none() {
            return false;
        }
        self.push_undo();
        if let Some(node) = self.selected_node_mut() {
            node.transform.translation[1] = node.world_half_height();
            return true;
        }
        false
    }

    /// Advance real-time animations by `dt` seconds. Returns `true` if geometry or lights moved.
    pub fn step_animation(&mut self, dt_sec: f32) -> (bool, bool) {
        self.animation_time += dt_sec;
        let t = self.animation_time;
        let mut geom_moved = false;
        let mut lights_moved = false;

        for node in &mut self.nodes {
            match node.animation {
                NodeAnimation::Static => {}
                NodeAnimation::SpinY { speed_deg_per_sec } => {
                    node.transform.rotation_deg[1] =
                        (node.transform.rotation_deg[1] + speed_deg_per_sec * dt_sec) % 360.0;
                    geom_moved = true;
                }
                NodeAnimation::HoverY {
                    base_y,
                    amplitude,
                    speed,
                    phase,
                } => {
                    node.transform.translation[1] = base_y + amplitude * (t * speed + phase).sin();
                    geom_moved = true;
                }
                NodeAnimation::OrbitY {
                    radius,
                    y,
                    speed,
                    phase,
                } => {
                    let a = t * speed + phase;
                    node.transform.translation = [radius * a.cos(), y, radius * a.sin()];
                    geom_moved = true;
                }
            }
        }

        for light in &mut self.lights {
            if light.orbit_radius > 0.01 && light.orbit_speed.abs() > 1e-4 {
                let a = t * light.orbit_speed + light.orbit_phase;
                light.light.position = [
                    light.orbit_radius * a.cos(),
                    light.base_y + 0.35 * (a * 1.7).sin(),
                    light.orbit_radius * a.sin(),
                ];
                lights_moved = true;
            }
        }

        (geom_moved, lights_moved)
    }

    /// Deterministically jump the scene timeline to `time_sec` (used by Time Slider scrubbing).
    pub fn set_animation_time(&mut self, time_sec: f32) -> (bool, bool) {
        let dt = time_sec - self.animation_time;
        if dt.abs() < 1e-6 {
            return (false, false);
        }
        self.step_animation(dt)
    }

    /// Execute a 3D command-line instruction against the live scene graph.
    ///
    /// Supported commands:
    /// - `polyCube`, `polySphere`, `polyCylinder`, `polyCone`, `polyTorus`, `polyPrism`, `polyCapsule`, `polyBevel`
    /// - `pointLight`, `duplicate`, `delete`, `drop`, `subdiv`, `undo`, `redo`
    /// - `move <x> <y> <z>`, `rotate <x> <y> <z>`, `scale <s>`, `select <name>`, `ls`, `help`
    pub fn execute_script_command(&mut self, raw: &str) -> Result<String, String> {
        let trimmed = raw.trim().trim_end_matches(';').trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        let cmd = parts[0].to_ascii_lowercase();
        match cmd.as_str() {
            "polycube" | "cube" => {
                let id = self.add_primitive(PrimitiveSpec::default_cube(), MaterialPreset::StudioClay);
                Ok(format!("// Result: Created pCube{id}"))
            }
            "polysphere" | "sphere" => {
                let id =
                    self.add_primitive(PrimitiveSpec::default_sphere(), MaterialPreset::MirrorChrome);
                Ok(format!("// Result: Created pSphere{id}"))
            }
            "polycylinder" | "cylinder" => {
                let id = self
                    .add_primitive(PrimitiveSpec::default_cylinder(), MaterialPreset::BrushedSteel);
                Ok(format!("// Result: Created pCylinder{id}"))
            }
            "polycone" | "cone" => {
                let id = self
                    .add_primitive(PrimitiveSpec::default_cone(), MaterialPreset::PolishedCopper);
                Ok(format!("// Result: Created pCone{id}"))
            }
            "polytorus" | "torus" => {
                let id = self.add_primitive(PrimitiveSpec::default_torus(), MaterialPreset::Gold24K);
                Ok(format!("// Result: Created pTorus{id}"))
            }
            "polyprism" | "prism" => {
                let id =
                    self.add_primitive(PrimitiveSpec::default_prism(), MaterialPreset::ClearGlass);
                Ok(format!("// Result: Created pPrism{id}"))
            }
            "polycapsule" | "capsule" => {
                let id = self.add_primitive(
                    PrimitiveSpec::default_capsule(),
                    MaterialPreset::EmeraldGlass,
                );
                Ok(format!("// Result: Created pCapsule{id}"))
            }
            "polybevel" | "bevel" => {
                let id = self.add_primitive(
                    PrimitiveSpec::default_beveled_block(),
                    MaterialPreset::FrostedAcrylic,
                );
                Ok(format!("// Result: Created pBevel{id}"))
            }
            "pointlight" | "light" => {
                let id = self.add_light();
                Ok(format!("// Result: Created pointLight{id}"))
            }
            "duplicate" | "dup" => match self.duplicate_selected() {
                Some(id) => Ok(format!("// Result: Duplicated node #{id}")),
                None => Err("// Error: Select an unlocked mesh before duplicating.".to_owned()),
            },
            "delete" | "del" => {
                if self.delete_selected() {
                    Ok("// Result: Deleted selected node.".to_owned())
                } else {
                    Err("// Error: Cannot delete locked or empty selection.".to_owned())
                }
            }
            "drop" => {
                if self.drop_selected_to_ground() {
                    Ok("// Result: Dropped selection onto Y = 0 ground plane.".to_owned())
                } else {
                    Err("// Error: No unlocked mesh selected.".to_owned())
                }
            }
            "subdiv" | "polysmooth" => {
                self.push_undo();
                if let Some(n) = self.selected_node_mut() {
                    n.modifiers.subdivisions = (n.modifiers.subdivisions + 1).min(2);
                    let lvl = n.modifiers.subdivisions;
                    let name = n.name.clone();
                    Ok(format!("// Result: {name}.subdivisions = {lvl}"))
                } else {
                    Err("// Error: No mesh selected.".to_owned())
                }
            }
            "move" if parts.len() >= 4 => {
                let x: f32 = parts[1].parse().map_err(|_| "// Error: invalid X".to_owned())?;
                let y: f32 = parts[2].parse().map_err(|_| "// Error: invalid Y".to_owned())?;
                let z: f32 = parts[3].parse().map_err(|_| "// Error: invalid Z".to_owned())?;
                self.push_undo();
                if let Some(n) = self.selected_node_mut() {
                    n.transform.translation = [x, y, z];
                    Ok(format!("// Result: move {x:.2} {y:.2} {z:.2}"))
                } else {
                    Err("// Error: No mesh selected.".to_owned())
                }
            }
            "rotate" if parts.len() >= 4 => {
                let x: f32 = parts[1].parse().map_err(|_| "// Error: invalid RX".to_owned())?;
                let y: f32 = parts[2].parse().map_err(|_| "// Error: invalid RY".to_owned())?;
                let z: f32 = parts[3].parse().map_err(|_| "// Error: invalid RZ".to_owned())?;
                self.push_undo();
                if let Some(n) = self.selected_node_mut() {
                    n.transform.rotation_deg = [x, y, z];
                    Ok(format!("// Result: rotate {x:.1} {y:.1} {z:.1}"))
                } else {
                    Err("// Error: No mesh selected.".to_owned())
                }
            }
            "scale" if parts.len() >= 2 => {
                let s: f32 = parts[1].parse().map_err(|_| "// Error: invalid scale".to_owned())?;
                let clamped = s.clamp(0.05, 10.0);
                self.push_undo();
                if let Some(n) = self.selected_node_mut() {
                    n.transform.scale = [clamped, clamped, clamped];
                    Ok(format!("// Result: scale {clamped:.2}"))
                } else {
                    Err("// Error: No mesh selected.".to_owned())
                }
            }
            "select" if parts.len() >= 2 => {
                let query = parts[1].to_ascii_lowercase();
                if let Some(node) = self
                    .nodes
                    .iter()
                    .find(|n| n.name.to_ascii_lowercase().contains(&query))
                {
                    let id = node.id;
                    let name = node.name.clone();
                    self.selected_node = Some(id);
                    Ok(format!("// Result: select -r {name}"))
                } else {
                    Err(format!("// Error: No node matching '{}'", parts[1]))
                }
            }
            "ls" => {
                let names: Vec<&str> = self.nodes.iter().map(|n| n.name.as_str()).collect();
                Ok(format!("// Result: {}", names.join(" ")))
            }
            "undo" => {
                if self.undo() {
                    Ok("// Result: Undo".to_owned())
                } else {
                    Err("// Warning: Undo queue is empty.".to_owned())
                }
            }
            "redo" => {
                if self.redo() {
                    Ok("// Result: Redo".to_owned())
                } else {
                    Err("// Warning: Redo queue is empty.".to_owned())
                }
            }
            "help" => Ok(
                "// Commands: polyCube polySphere polyCylinder polyCone polyTorus polyPrism polyCapsule polyBevel pointLight duplicate delete drop subdiv move x y z rotate x y z scale s select <name> ls undo redo"
                    .to_owned(),
            ),
            _ => Err(format!("// Error: Unknown command '{}'. Try 'help'.", parts[0])),
        }
    }

    /// Compute combined bounding sphere of all unlocked visible objects (`A` Frame All).
    pub fn scene_bounding_sphere(&self) -> ([f32; 3], f32) {
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        let mut found = false;
        for node in &self.nodes {
            if !node.visible || node.locked {
                continue;
            }
            let (c, r) = node.world_bounding_sphere();
            for i in 0..3 {
                min_p[i] = min_p[i].min(c[i] - r);
                max_p[i] = max_p[i].max(c[i] + r);
            }
            found = true;
        }
        if !found {
            return ([0.0, 1.0, 0.0], 2.5);
        }
        let center = [
            0.5 * (min_p[0] + max_p[0]),
            0.5 * (min_p[1] + max_p[1]),
            0.5 * (min_p[2] + max_p[2]),
        ];
        let dx = max_p[0] - center[0];
        let dy = max_p[1] - center[1];
        let dz = max_p[2] - center[2];
        let radius = (dx * dx + dy * dy + dz * dz).sqrt().max(0.8);
        (center, radius)
    }

    /// Exact Möller–Trumbore ray-triangle picking against all visible scene nodes.
    /// Prefers unlocked selectable objects unless only locked background geometry is hit.
    pub fn pick_ray(&self, origin: [f32; 3], dir: [f32; 3]) -> Option<PickHit> {
        let mut best_unlocked: Option<PickHit> = None;
        let mut best_any: Option<PickHit> = None;

        for node in &self.nodes {
            if !node.visible {
                continue;
            }
            // Fast bounding sphere reject first
            let (center, radius) = node.world_bounding_sphere();
            if !ray_hits_sphere(origin, dir, center, radius * 1.15) {
                continue;
            }
            let mesh = build_primitive_mesh(node.primitive, node.modifiers);
            let mat = node.transform.to_matrix3x4();
            for tri in mesh.indices.as_chunks::<3>().0 {
                let v0 = apply_mat3x4(&mat, mesh.positions[tri[0] as usize]);
                let v1 = apply_mat3x4(&mat, mesh.positions[tri[1] as usize]);
                let v2 = apply_mat3x4(&mat, mesh.positions[tri[2] as usize]);
                if let Some(t) = ray_triangle(origin, dir, v0, v1, v2) {
                    let hit = PickHit {
                        node_id: node.id,
                        distance: t,
                        hit_point: [
                            origin[0] + dir[0] * t,
                            origin[1] + dir[1] * t,
                            origin[2] + dir[2] * t,
                        ],
                    };
                    if best_any.is_none_or(|b| t < b.distance) {
                        best_any = Some(hit);
                    }
                    if !node.locked && best_unlocked.is_none_or(|b| t < b.distance) {
                        best_unlocked = Some(hit);
                    }
                }
            }
        }

        best_unlocked.or(best_any)
    }

    /// Compile the editable document into ProGPU's [`RayTracingScene`] for multi-tier rendering.
    pub fn compile_to_progpu(&self, camera: RayTracingCamera) -> RayTracingScene {
        let mut meshes: Vec<RayTracingMesh> = Vec::with_capacity(self.nodes.len());
        let mut materials: Vec<RayTracingMaterial> = Vec::with_capacity(self.nodes.len().max(1));
        let mut instances: Vec<RayTracingInstance> = Vec::with_capacity(self.nodes.len());

        for node in &self.nodes {
            if !node.visible {
                continue;
            }
            let mesh_idx = meshes.len();
            let mat_idx = materials.len();
            meshes.push(build_primitive_mesh(node.primitive, node.modifiers));
            materials.push(node.material);
            instances.push(RayTracingInstance {
                mesh_index: mesh_idx,
                material_index: mat_idx,
                transform: node.transform.to_matrix3x4(),
                custom_data: node.id,
                mask: 0xFF,
            });
        }

        if materials.is_empty() {
            materials.push(MaterialPreset::StudioClay.material());
        }

        let lights: Vec<RayTracingPointLight> = self
            .lights
            .iter()
            .filter(|l| l.visible)
            .map(|l| l.light)
            .collect();

        RayTracingScene {
            name: self.title.clone(),
            description: format!(
                "{} ({} objects, {} lights)",
                self.title,
                self.nodes.len(),
                lights.len()
            ),
            camera,
            sky: self.sky.to_ray_tracing_sky(),
            meshes,
            materials,
            instances,
            lights,
        }
    }
}

fn apply_mat3x4(m: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn ray_hits_sphere(orig: [f32; 3], dir: [f32; 3], center: [f32; 3], radius: f32) -> bool {
    let oc = [
        orig[0] - center[0],
        orig[1] - center[1],
        orig[2] - center[2],
    ];
    let b = dot3(oc, dir);
    let c = dot3(oc, oc) - radius * radius;
    let disc = b * b - c;
    disc >= 0.0 && (-b + disc.sqrt()) > 0.0
}

fn ray_triangle(
    orig: [f32; 3],
    dir: [f32; 3],
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> Option<f32> {
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
    let p = cross3(dir, e2);
    let det = dot3(e1, p);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = [orig[0] - v0[0], orig[1] - v0[1], orig[2] - v0[2]];
    let u = dot3(tvec, p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross3(tvec, e1);
    let v = dot3(dir, q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot3(e2, q) * inv_det;
    if t > 1e-4 { Some(t) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_redo_and_picking_work_reliably() {
        let mut doc = SceneDocument::new("Test");
        let id = doc.add_primitive(PrimitiveSpec::default_sphere(), MaterialPreset::Gold24K);
        assert_eq!(doc.nodes.len(), 1);
        let hit = doc.pick_ray([0.0, 0.65, 5.0], [0.0, 0.0, -1.0]);
        assert!(hit.is_some());
        assert_eq!(hit.unwrap().node_id, id);

        let dup = doc.duplicate_selected().unwrap();
        assert_eq!(doc.nodes.len(), 2);
        assert_ne!(dup, id);
        assert!(doc.undo());
        assert_eq!(doc.nodes.len(), 1);
        assert!(doc.redo());
        assert_eq!(doc.nodes.len(), 2);

        let res = doc.execute_script_command("polyTorus;").unwrap();
        assert!(res.contains("pTorus"));
        assert_eq!(doc.nodes.len(), 3);
        let mv = doc.execute_script_command("move 1.5 2.0 -0.5").unwrap();
        assert!(mv.contains("1.50"));
        assert_eq!(
            doc.selected_node().unwrap().transform.translation,
            [1.5, 2.0, -0.5]
        );
    }
}
