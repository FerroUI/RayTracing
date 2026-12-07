//! Reusable 3D DCC Ray Tracing Studio UI shell built on **WinUI 3** (`ferroui-theme-studio`),
//! **FerroRibbon**, **FerroDock**, and **TreeDataGrid**.

pub mod dock_layout;
pub mod menu_status;
pub mod outliner;
pub mod property_grid;
pub mod ribbon;
pub mod studio;
pub mod timeline;
pub mod viewport;
pub mod viewport_overlay;

pub use studio::RayTracingStudio;
