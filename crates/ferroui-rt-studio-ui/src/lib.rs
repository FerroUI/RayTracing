//! Reusable 3D DCC Ray Tracing Studio UI shell built on **WinUI 3** (`ferroui-theme-studio`),
//! **FerroRibbon**, **FerroDock**, and **TreeDataGrid**.

pub mod dock_layout;
pub mod outliner;
pub mod property_grid;
pub mod ribbon;
pub mod studio;
pub mod viewport;

pub use studio::RayTracingStudio;
