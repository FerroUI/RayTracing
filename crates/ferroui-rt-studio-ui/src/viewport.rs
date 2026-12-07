//! Zero-allocation persistent [`WriteableBitmap`] viewport presenter.
//!
//! Reuses the same `WriteableBitmap` (and ProGPU GPU texture slot via `ProGpuBitmap`'s internal
//! atomic version counter) across frames of matching dimensions, eliminating per-frame bitmap
//! allocations and GC/texture churn while smoothly resizing when IPR scaling or resolution changes.

use ferroui_base::media::IImage;
use ferroui_base::media::imaging::WriteableBitmap;
use ferroui_base::platform::{AlphaFormat, PixelFormat};
use ferroui_base::{PixelSize, Ref, Vector};
use ferroui_controls::Image;
use std::rc::Rc;

/// Persistent bitmap presenter attached to a FerroUI [`Image`] viewport control.
pub struct ViewportPresenter {
    bitmap: Option<Rc<WriteableBitmap>>,
    width: u32,
    height: u32,
}

impl Default for ViewportPresenter {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewportPresenter {
    pub fn new() -> Self {
        Self {
            bitmap: None,
            width: 0,
            height: 0,
        }
    }

    /// Push packed `RGBA8` pixels into `image` with zero bitmap allocations when dimensions match.
    pub fn present(&mut self, image: &Ref<Image>, width: u32, height: u32, rgba: &[u8]) {
        if width == 0 || height == 0 || rgba.len() != (width as usize) * (height as usize) * 4 {
            return;
        }

        let needs_new = self.bitmap.is_none() || self.width != width || self.height != height;
        if needs_new {
            let bmp = Rc::new(WriteableBitmap::from_pixels(
                PixelFormat::RGBA8888,
                AlphaFormat::Unpremul,
                rgba,
                PixelSize::new(width as i32, height as i32),
                Vector::new(96.0, 96.0),
                (width * 4) as i32,
            ));
            let source: Rc<dyn IImage> = bmp.clone();
            image.set_source(Some(source));
            self.bitmap = Some(bmp);
            self.width = width;
            self.height = height;
            return;
        }

        if let Some(bmp) = self.bitmap.as_ref() {
            let locked = bmp.lock();
            let dst_stride = locked.row_bytes() as usize;
            let src_stride = (width as usize) * 4;
            locked.with_data(&mut |dst| {
                if dst_stride == src_stride && dst.len() >= rgba.len() {
                    dst[..rgba.len()].copy_from_slice(rgba);
                } else {
                    for y in 0..height as usize {
                        let s0 = y * src_stride;
                        let d0 = y * dst_stride;
                        if d0 + src_stride <= dst.len() {
                            dst[d0..d0 + src_stride].copy_from_slice(&rgba[s0..s0 + src_stride]);
                        }
                    }
                }
            });
            locked.dispose();
            image.invalidate_visual();
        }
    }

    pub fn current_dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}
