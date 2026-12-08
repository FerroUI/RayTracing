//! Reusable headless 3D studio scene graph, parametric modeling primitives & mesh modifiers,
//! industry-standard DCC camera rig (orbit/pan/dolly/view-presets/focus), exact ray-triangle
//! viewport picking, undo/redo history, material library, lighting studio, and curated scenes
//! (including live real-time animated ray tracing showcases).

pub mod camera;
pub mod materials;
pub mod modeler;
pub mod presets;
pub mod scene_doc;

pub use camera::{CameraBookmark, CameraPresetView, StudioCameraRig};
pub use materials::{LightingPreset, MaterialKind, MaterialPreset, SkyRig};
pub use modeler::{
    MeshModifiers, PrimitiveSpec, Transform3D, TransformTool, apply_mesh_modifiers,
    build_primitive_mesh,
};
pub use presets::{StudioPresetScene, build_studio_preset};
pub use scene_doc::{CustomMeshRef, LightNode, NodeId, PickHit, SceneDocument, SceneNode};
