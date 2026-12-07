//! Reusable modern dark-neutral 3D Studio UI workspace shell for FerroUI + ProGPU ray tracing.

pub mod studio;
pub mod theme;
pub mod viewport;

pub use studio::{RayTracingStudio, StudioWorkspaceMode};
pub use viewport::ViewportPresenter;
