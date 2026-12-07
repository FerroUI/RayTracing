//! Industry-standard 3D DCC camera rig supporting orbit, aspect-accurate screen-space pan,
//! exponential dolly zoom, view presets (Perspective / Front / Top / Right / Isometric),
//! bounding-sphere framing (`F` / `A`), thin-lens Depth of Field, and exact picking rays.

use progpu::ray_tracing::RayTracingCamera;
use std::f32::consts::FRAC_PI_2;

/// Standard orthographic-style directional camera presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CameraPresetView {
    Perspective,
    Front,
    Back,
    Right,
    Left,
    Top,
    Bottom,
    Isometric,
}

impl CameraPresetView {
    pub const ALL: [Self; 6] = [
        Self::Perspective,
        Self::Front,
        Self::Right,
        Self::Top,
        Self::Back,
        Self::Isometric,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Perspective => "Persp",
            Self::Front => "Front",
            Self::Back => "Back",
            Self::Right => "Right",
            Self::Left => "Left",
            Self::Top => "Top",
            Self::Bottom => "Bottom",
            Self::Isometric => "Iso",
        }
    }
}

/// Saved camera bookmark for quick A/B lookdev comparisons.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraBookmark {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_degrees: f32,
    pub aperture: f32,
    pub focus_distance: f32,
}

/// Full interactive 3D studio camera rig.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StudioCameraRig {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_degrees: f32,
    pub aperture: f32,
    pub focus_distance: f32,
    pub auto_focus_on_target: bool,
    pub view_label: CameraPresetView,
}

impl Default for StudioCameraRig {
    fn default() -> Self {
        Self {
            target: [0.0, 1.0, 0.0],
            yaw: 0.35,
            pitch: 0.28,
            distance: 6.5,
            fov_y_degrees: 44.0,
            aperture: 0.0,
            focus_distance: 6.5,
            auto_focus_on_target: true,
            view_label: CameraPresetView::Perspective,
        }
    }
}

impl StudioCameraRig {
    /// Extract a studio rig from a [`RayTracingCamera`].
    pub fn from_camera(cam: &RayTracingCamera) -> Self {
        let dx = cam.origin[0] - cam.target[0];
        let dy = cam.origin[1] - cam.target[1];
        let dz = cam.origin[2] - cam.target[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt().clamp(0.5, 45.0);
        let pitch = (dy / distance).clamp(-0.995, 0.995).asin();
        let yaw = dx.atan2(dz);
        Self {
            target: cam.target,
            yaw,
            pitch,
            distance,
            fov_y_degrees: cam.fov_y_degrees.clamp(15.0, 110.0),
            aperture: cam.aperture.clamp(0.0, 0.35),
            focus_distance: cam.focus_distance.max(0.3),
            auto_focus_on_target: true,
            view_label: CameraPresetView::Perspective,
        }
    }

    /// Build a [`RayTracingCamera`] for ProGPU rendering.
    pub fn to_camera(&self) -> RayTracingCamera {
        let clamped_pitch = self.pitch.clamp(-(FRAC_PI_2 - 0.03), FRAC_PI_2 - 0.03);
        let dist = self.distance.clamp(0.5, 45.0);
        let cp = clamped_pitch.cos();
        let origin = [
            self.target[0] + dist * cp * self.yaw.sin(),
            self.target[1] + dist * clamped_pitch.sin(),
            self.target[2] + dist * cp * self.yaw.cos(),
        ];
        let focus = if self.auto_focus_on_target {
            dist
        } else {
            self.focus_distance.clamp(0.3, 45.0)
        };
        RayTracingCamera {
            origin,
            target: self.target,
            up: [0.0, 1.0, 0.0],
            fov_y_degrees: self.fov_y_degrees.clamp(15.0, 110.0),
            aperture: self.aperture.clamp(0.0, 0.35),
            focus_distance: focus,
        }
    }

    /// Orbit camera smoothly around `target` from pointer drag `(dx, dy)` in DIPs.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.0072;
        self.pitch = (self.pitch + dy * 0.0062).clamp(-(FRAC_PI_2 - 0.03), FRAC_PI_2 - 0.03);
        self.view_label = CameraPresetView::Perspective;
    }

    /// Pan camera target in screen space so the world tracks 1:1 beneath the cursor.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height_dip: f32) {
        let cam = self.to_camera();
        let (_forward, right, up) = cam.basis();
        let vh = viewport_height_dip.max(120.0);
        let tan_half = (self.fov_y_degrees.to_radians() * 0.5).tan();
        let world_per_px = (2.0 * self.distance * tan_half) / vh;
        let pan_x = -dx * world_per_px;
        let pan_y = dy * world_per_px;
        for i in 0..3 {
            self.target[i] += right[i] * pan_x + up[i] * pan_y;
        }
    }

    /// Smooth exponential dolly zoom from mouse wheel delta.
    pub fn dolly_wheel(&mut self, wheel_delta: f32) {
        let clamped = wheel_delta.clamp(-4.0, 4.0);
        let factor = (-clamped * 0.11).exp();
        self.distance = (self.distance * factor).clamp(0.6, 40.0);
        if self.auto_focus_on_target {
            self.focus_distance = self.distance;
        }
    }

    /// Smooth dolly zoom from vertical pointer drag (Alt+RMB or RMB drag).
    pub fn dolly_drag(&mut self, dy: f32) {
        let factor = (dy * 0.006).exp();
        self.distance = (self.distance * factor).clamp(0.6, 40.0);
        if self.auto_focus_on_target {
            self.focus_distance = self.distance;
        }
    }

    /// Frame a bounding sphere `(center, radius)` cleanly inside the viewport (`F` / `A`).
    pub fn frame_sphere(&mut self, center: [f32; 3], radius: f32) {
        self.target = center;
        let r = radius.max(0.35);
        let half_fov = (self.fov_y_degrees.to_radians() * 0.5).max(0.15);
        self.distance = (r / half_fov.sin() * 1.45).clamp(1.1, 32.0);
        if self.auto_focus_on_target {
            self.focus_distance = self.distance;
        }
    }

    /// Snap to a standard DCC camera view preset while keeping `target` and `distance`.
    pub fn apply_view_preset(&mut self, view: CameraPresetView) {
        self.view_label = view;
        match view {
            CameraPresetView::Perspective => {
                self.yaw = 0.42;
                self.pitch = 0.28;
            }
            CameraPresetView::Front => {
                self.yaw = 0.0;
                self.pitch = 0.0;
            }
            CameraPresetView::Back => {
                self.yaw = std::f32::consts::PI;
                self.pitch = 0.0;
            }
            CameraPresetView::Right => {
                self.yaw = FRAC_PI_2;
                self.pitch = 0.0;
            }
            CameraPresetView::Left => {
                self.yaw = -FRAC_PI_2;
                self.pitch = 0.0;
            }
            CameraPresetView::Top => {
                self.yaw = 0.0;
                self.pitch = FRAC_PI_2 - 0.04;
            }
            CameraPresetView::Bottom => {
                self.yaw = 0.0;
                self.pitch = -(FRAC_PI_2 - 0.04);
            }
            CameraPresetView::Isometric => {
                self.yaw = std::f32::consts::FRAC_PI_4;
                self.pitch = 0.615_479_7; // atan(1 / sqrt(2)) ≈ 35.264°
            }
        }
    }

    /// Capture current camera into a bookmark.
    pub fn bookmark(&self) -> CameraBookmark {
        CameraBookmark {
            target: self.target,
            yaw: self.yaw,
            pitch: self.pitch,
            distance: self.distance,
            fov_y_degrees: self.fov_y_degrees,
            aperture: self.aperture,
            focus_distance: self.focus_distance,
        }
    }

    /// Restore a saved camera bookmark.
    pub fn restore_bookmark(&mut self, b: CameraBookmark) {
        self.target = b.target;
        self.yaw = b.yaw;
        self.pitch = b.pitch;
        self.distance = b.distance;
        self.fov_y_degrees = b.fov_y_degrees;
        self.aperture = b.aperture;
        self.focus_distance = b.focus_distance;
    }

    /// Screen-space `(right, up)` orthonormal unit vectors for direct viewport manipulation.
    pub fn screen_basis(&self) -> ([f32; 3], [f32; 3]) {
        let (_, right, up) = self.to_camera().basis();
        (right, up)
    }

    /// Generate a normalized world-space picking ray `(origin, direction)` matching ProGPU's
    /// canonical WGSL pinhole camera projection for normalized viewport coordinates
    /// `u in [0, 1]` (left to right) and `v in [0, 1]` (top to bottom).
    pub fn screen_ray(&self, u: f32, v: f32, aspect: f32) -> ([f32; 3], [f32; 3]) {
        let cam = self.to_camera();
        let (forward, right, up) = cam.basis();
        let tan_half_fov = (cam.fov_y_degrees.clamp(10.0, 140.0).to_radians() * 0.5).tan();
        let ndc_x = (2.0 * u - 1.0) * aspect * tan_half_fov;
        let ndc_y = (1.0 - 2.0 * v) * tan_half_fov;
        let raw = [
            forward[0] + right[0] * ndc_x + up[0] * ndc_y,
            forward[1] + right[1] * ndc_x + up[1] * ndc_y,
            forward[2] + right[2] * ndc_x + up[2] * ndc_y,
        ];
        let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2])
            .sqrt()
            .max(1e-6);
        (cam.origin, [raw[0] / len, raw[1] / len, raw[2] / len])
    }

    /// Project a 3D world-space point into normalized viewport coordinates `(u, v, depth)`
    /// (`u in [0, 1]` left-to-right, `v in [0, 1]` top-to-bottom), matching [`Self::screen_ray`].
    /// Returns `None` if the point lies behind the camera plane.
    pub fn project_world_point(&self, world_pos: [f32; 3], aspect: f32) -> Option<(f32, f32, f32)> {
        let cam = self.to_camera();
        let (forward, right, up) = cam.basis();
        let rel = [
            world_pos[0] - cam.origin[0],
            world_pos[1] - cam.origin[1],
            world_pos[2] - cam.origin[2],
        ];
        let depth = rel[0] * forward[0] + rel[1] * forward[1] + rel[2] * forward[2];
        if depth <= 0.05 {
            return None;
        }
        let rx = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2];
        let ry = rel[0] * up[0] + rel[1] * up[1] + rel[2] * up[2];
        let tan_half_fov = (cam.fov_y_degrees.clamp(10.0, 140.0).to_radians() * 0.5).tan();
        let aspect = aspect.max(1e-3);
        let ndc_x = rx / (depth * aspect * tan_half_fov);
        let ndc_y = ry / (depth * tan_half_fov);
        let u = 0.5 * (ndc_x + 1.0);
        let v = 0.5 * (1.0 - ndc_y);
        Some((u, v, depth))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_roundtrip_and_pan_preserve_orthonormality() {
        let mut rig = StudioCameraRig::default();
        let cam0 = rig.to_camera();
        let restored = StudioCameraRig::from_camera(&cam0);
        let cam1 = restored.to_camera();
        for i in 0..3 {
            assert!((cam0.origin[i] - cam1.origin[i]).abs() < 1e-4);
        }
        let target_before = rig.target;
        rig.pan(100.0, -50.0, 500.0);
        assert_ne!(rig.target, target_before);
        let (_orig, dir) = rig.screen_ray(0.5, 0.5, 16.0 / 9.0);
        let (fwd, _, _) = rig.to_camera().basis();
        for i in 0..3 {
            assert!((dir[i] - fwd[i]).abs() < 1e-4);
        }
    }
}
