//! macOS IOSurface ↔ Metal ↔ wgpu zero-copy substrate.
//!
//! Phase 0.6 (decode) hops through host memory:
//!   VT decoder → CVPixelBuffer → `av_hwframe_transfer_data` → NV12 host
//!     → swscale → packed RGB8 → `queue.write_texture` → wgpu compute
//!
//! Phase 0.6.5 (this module) skips the host-memory hop on the decode
//! side:
//!   VT decoder → CVPixelBuffer → CVPixelBufferGetIOSurface
//!     → MTLTexture (Y as R8Unorm, UV as Rg8Unorm) → wgpu::Texture
//!     → compute kernel reads Y + UV planes directly
//!
//! That saves the `av_hwframe_transfer_data` memcpy (~50 MB / 8K frame /
//! stream) PLUS the `queue.write_texture` upload of the same size — a
//! couple-hundred-MB-per-frame bandwidth win at 8K dual-stream.
//!
//! The NV12-aware EAC assembly kernel that consumes these textures
//! lands in Phase 0.6.6 (`nv12_to_eac_cross.wgsl`).
//!
//! ## Implementation notes
//!
//! - `RetainedIOSurface` retains past the AVFrame's recycle window —
//!   VideoToolbox-decoded `AVFrame`s own their CVPixelBuffer only for
//!   the lifetime of the frame; once the frame is reused for the
//!   next decoded packet, the CVPixelBuffer (and its IOSurface) are
//!   gone unless we hold our own retain.
//! - The Cocoa "new" prefix on `newTextureWithDescriptor:iosurface:plane:`
//!   means the returned MTLTexture is `+1` retained — we wrap with
//!   `metal::Texture::from_ptr` which DOESN'T add another retain.
//! - On Apple Silicon's unified memory, `MTLStorageMode::Shared` is
//!   the right storage mode for IOSurface-backed textures: writes
//!   from VideoToolbox / Metal compute / wgpu-hal are all visible to
//!   each other without explicit synchronisation barriers.
//! - The `metal = "0.28"` and `wgpu = "0.20"` pins are not arbitrary —
//!   they MUST match what wgpu-hal's Metal layer expects internally,
//!   otherwise the `metal::Texture` type we pass into
//!   `Device::texture_from_raw` fails to round-trip and the hal escape
//!   silently produces a broken `wgpu::Texture`.

#![cfg(target_os = "macos")]

use crate::{Error, Result};
use ffmpeg_next as ffmpeg;
use foreign_types::{ForeignType, ForeignTypeRef};
use objc::{msg_send, sel, sel_impl};
// objc2 types for the wgpu-hal 29 Metal boundary (see `metal_device_retained`
// / `objc2_texture_from_metal`). metal-rs (`metal::…`) is always fully
// qualified in this module, so these bare names never clash with it.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLDevice, MTLTexture, MTLTextureType};
use std::ffi::c_void;
use std::ptr::NonNull;

// ─── Raw FFI ──────────────────────────────────────────────────────────

/// Opaque IOSurface reference. CFType-retain-managed.
pub type IOSurfaceRef = *mut c_void;
/// Opaque CVPixelBuffer reference. CFType-retain-managed.
pub type CVPixelBufferRef = *mut c_void;
type CFTypeRef = *const c_void;

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    fn CFRelease(cf: CFTypeRef);
}

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    /// Get-Rule: returned IOSurface is NOT retained by this call.
    /// Returns NULL if the pixel buffer isn't IOSurface-backed.
    fn CVPixelBufferGetIOSurface(pixel_buffer: CVPixelBufferRef) -> IOSurfaceRef;
    fn CVPixelBufferGetPixelFormatType(pixel_buffer: CVPixelBufferRef) -> u32;

    /// Create a CVPixelBuffer with the given width / height / pixel
    /// format and attribute dictionary. Returns 0 (kCVReturnSuccess)
    /// on success and writes the buffer to `pixel_buffer_out`. The
    /// returned buffer is `+1` retained (Create-Rule).
    fn CVPixelBufferCreate(
        allocator: CFAllocatorRef,
        width: usize,
        height: usize,
        pixel_format_type: u32,
        pixel_buffer_attributes: CFDictionaryRef,
        pixel_buffer_out: *mut CVPixelBufferRef,
    ) -> i32;
}

// FourCC for BGRA 32-bit. Matches `kCVPixelFormatType_32BGRA` in CoreVideo.
const K_CV_PIXEL_FORMAT_TYPE_32BGRA: u32 = u32::from_be_bytes(*b"BGRA");

type CFAllocatorRef = *const c_void;
type CFDictionaryRef = *const c_void;

#[link(name = "IOSurface", kind = "framework")]
extern "C" {
    fn IOSurfaceGetPlaneCount(s: IOSurfaceRef) -> usize;
    fn IOSurfaceGetWidthOfPlane(s: IOSurfaceRef, plane: usize) -> usize;
    fn IOSurfaceGetHeightOfPlane(s: IOSurfaceRef, plane: usize) -> usize;
    fn IOSurfaceGetBytesPerRowOfPlane(s: IOSurfaceRef, plane: usize) -> usize;
    fn IOSurfaceGetBytesPerElementOfPlane(s: IOSurfaceRef, plane: usize) -> usize;
    fn IOSurfaceLookup(id: u32) -> IOSurfaceRef;
    fn IOSurfaceGetID(s: IOSurfaceRef) -> u32;
    fn IOSurfaceLock(s: IOSurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(s: IOSurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceGetBaseAddress(s: IOSurfaceRef) -> *mut c_void;
    fn IOSurfaceGetBaseAddressOfPlane(s: IOSurfaceRef, plane: usize) -> *mut c_void;
    fn IOSurfaceGetWidth(s: IOSurfaceRef) -> usize;
    fn IOSurfaceGetHeight(s: IOSurfaceRef) -> usize;
    fn IOSurfaceGetBytesPerRow(s: IOSurfaceRef) -> usize;
}

// ─── RAII wrapper ─────────────────────────────────────────────────────

/// RAII wrapper around an IOSurface that holds a `CFRetain` reference.
/// `Drop` does `CFRelease`. See `extract_iosurface_from_vt_frame` for
/// the lifetime rationale (CVPixelBuffer goes away when the AVFrame
/// recycles; the IOSurface needs its own retain to outlive that).
pub struct RetainedIOSurface {
    inner: NonNull<c_void>,
}

impl RetainedIOSurface {
    /// Retain an IOSurface obtained via Get-Rule API (e.g.
    /// `CVPixelBufferGetIOSurface`).
    ///
    /// # Safety
    /// `iosurface` must be a valid, currently-retained IOSurfaceRef.
    pub unsafe fn retain(iosurface: IOSurfaceRef) -> Self {
        let inner = NonNull::new(iosurface)
            .expect("RetainedIOSurface::retain: NULL IOSurfaceRef");
        let retained = CFRetain(inner.as_ptr() as CFTypeRef);
        Self {
            inner: NonNull::new(retained as *mut c_void)
                .expect("CFRetain returned NULL"),
        }
    }

    /// A global IOSurface by its ID (`IOSurfaceLookup`, +1 create rule —
    /// no extra retain): how `braw_helper --zerocopy`'s pool is shared.
    /// `None` when no such surface exists (the helper is gone and nobody
    /// else holds it).
    pub fn lookup(id: u32) -> Option<Self> {
        let raw = unsafe { IOSurfaceLookup(id) };
        NonNull::new(raw).map(|inner| Self { inner })
    }
    pub fn id(&self) -> u32 { unsafe { IOSurfaceGetID(self.as_raw()) } }
    pub fn width(&self) -> usize { unsafe { IOSurfaceGetWidth(self.as_raw()) } }
    pub fn height(&self) -> usize { unsafe { IOSurfaceGetHeight(self.as_raw()) } }
    pub fn bytes_per_row(&self) -> usize { unsafe { IOSurfaceGetBytesPerRow(self.as_raw()) } }
    /// Copy the surface's pixels out through the CPU (read lock): for
    /// checks and tests, not the render path.
    pub fn read_rows(&self) -> Vec<u8> {
        const READ_ONLY: u32 = 1;
        let (w, h, bpr) = (self.width(), self.height(), self.bytes_per_row());
        let bpe = self.plane_bytes_per_element(0).max(1);
        let mut out = vec![0u8; w * h * bpe];
        unsafe {
            IOSurfaceLock(self.as_raw(), READ_ONLY, std::ptr::null_mut());
            let base = IOSurfaceGetBaseAddress(self.as_raw()) as *const u8;
            if !base.is_null() {
                for y in 0..h {
                    std::ptr::copy_nonoverlapping(base.add(y * bpr), out.as_mut_ptr().add(y * w * bpe), w * bpe);
                }
            }
            IOSurfaceUnlock(self.as_raw(), READ_ONLY, std::ptr::null_mut());
        }
        out
    }
    /// Read one plane through the CPU: `f(bytes, bytes_per_row)` runs with the
    /// surface locked for reading, `bytes` being the whole plane
    /// (`bytes_per_row × rows`, row padding included). `None` when the
    /// surface cannot be locked or has no such plane. The caller must have
    /// let every GPU write to the surface finish first.
    pub fn with_plane_bytes<R>(&self, plane: usize, f: impl FnOnce(&[u8], usize) -> R) -> Option<R> {
        const READ_ONLY: u32 = 1;
        if plane >= self.plane_count() { return None; }
        unsafe {
            if IOSurfaceLock(self.as_raw(), READ_ONLY, std::ptr::null_mut()) != 0 {
                return None;
            }
            let base = IOSurfaceGetBaseAddressOfPlane(self.as_raw(), plane) as *const u8;
            let stride = self.plane_bytes_per_row(plane);
            let rows = self.plane_height(plane);
            let out = if base.is_null() || stride == 0 || rows == 0 {
                None
            } else {
                Some(f(std::slice::from_raw_parts(base, stride * rows), stride))
            };
            IOSurfaceUnlock(self.as_raw(), READ_ONLY, std::ptr::null_mut());
            out
        }
    }
    pub fn as_raw(&self) -> IOSurfaceRef { self.inner.as_ptr() }
    pub fn plane_count(&self) -> usize { unsafe { IOSurfaceGetPlaneCount(self.as_raw()) } }
    pub fn plane_width(&self, p: usize) -> usize { unsafe { IOSurfaceGetWidthOfPlane(self.as_raw(), p) } }
    pub fn plane_height(&self, p: usize) -> usize { unsafe { IOSurfaceGetHeightOfPlane(self.as_raw(), p) } }
    pub fn plane_bytes_per_row(&self, p: usize) -> usize { unsafe { IOSurfaceGetBytesPerRowOfPlane(self.as_raw(), p) } }
    /// Bytes per element of a plane: 1 for an 8-bit (NV12) plane, 2 for P010.
    pub fn plane_bytes_per_element(&self, p: usize) -> usize { unsafe { IOSurfaceGetBytesPerElementOfPlane(self.as_raw(), p) } }
}

impl Drop for RetainedIOSurface {
    fn drop(&mut self) {
        unsafe { CFRelease(self.inner.as_ptr() as CFTypeRef); }
    }
}

// SAFETY: IOSurface is internally thread-safe; cross-process sharing
// is its design purpose. CFRetain/CFRelease are atomic.
unsafe impl Send for RetainedIOSurface {}
unsafe impl Sync for RetainedIOSurface {}

// ─── NV12-shaped descriptor (cached plane geometry) ───────────────────

/// An NV12 IOSurface + its plane geometry pre-cached so callers don't
/// re-cross the FFI boundary every frame.
pub struct IOSurfaceNv12Descriptor {
    pub surface: RetainedIOSurface,
    /// Full-frame Y-plane width (== UV-plane width × 2).
    pub width: u32,
    /// Full-frame Y-plane height (== UV-plane height × 2).
    pub height: u32,
    pub y_bytes_per_row: u32,
    pub uv_bytes_per_row: u32,
}

impl IOSurfaceNv12Descriptor {
    pub fn new(surface: RetainedIOSurface) -> Result<Self> {
        if surface.plane_count() != 2 {
            return Err(Error::Ffmpeg(format!(
                "expected NV12 (2 planes), got {} planes", surface.plane_count()
            )));
        }
        let width = surface.plane_width(0) as u32;
        let height = surface.plane_height(0) as u32;
        let y_bytes_per_row = surface.plane_bytes_per_row(0) as u32;
        let uv_bytes_per_row = surface.plane_bytes_per_row(1) as u32;
        Ok(Self { surface, width, height, y_bytes_per_row, uv_bytes_per_row })
    }
}

// ─── FFmpeg-side extraction ───────────────────────────────────────────

/// Pull the IOSurface backing a VideoToolbox-decoded `AVFrame`.
/// FFmpeg's VT hwaccel stores the `CVPixelBufferRef` at
/// `AVFrame::data[3]`. We get its IOSurface (Get-Rule) and `CFRetain`
/// it so the surface outlives the AVFrame (which gets reused or
/// freed on the next decode iteration).
pub fn extract_iosurface_from_vt_frame(
    frame: &ffmpeg::frame::Video,
) -> Result<RetainedIOSurface> {
    let fmt = frame.format();
    if fmt != ffmpeg::format::Pixel::VIDEOTOOLBOX {
        return Err(Error::Ffmpeg(format!(
            "frame is not VideoToolbox-decoded (format = {fmt:?})"
        )));
    }
    // SAFETY: `data[3]` is a Copy pointer field on AVFrame; we read it
    // strictly within this borrow of `frame`. ffmpeg-next's `as_ptr`
    // is unsafe because the returned pointer's lifetime is tied to the
    // caller's borrow; we never extend it past this block.
    let cv_pix_buf: CVPixelBufferRef = unsafe {
        let raw_frame = frame.as_ptr();
        (*raw_frame).data[3] as CVPixelBufferRef
    };
    if cv_pix_buf.is_null() {
        return Err(Error::Ffmpeg(
            "AVFrame::data[3] NULL (VT decoder produced no CVPixelBuffer)".into()
        ));
    }
    let iosurface = unsafe { CVPixelBufferGetIOSurface(cv_pix_buf) };
    if iosurface.is_null() {
        return Err(Error::Ffmpeg(
            "CVPixelBufferGetIOSurface returned NULL".into()
        ));
    }
    // Get-Rule → we own no retain yet. Retain to extend lifetime.
    Ok(unsafe { RetainedIOSurface::retain(iosurface) })
}

/// Retain the `CVPixelBuffer` a VideoToolbox-decoded frame holds at
/// `AVFrame::data[3]`, so it outlives the AVFrame (reused on the next
/// decode). Used by the zero-copy denoise path, which feeds the decoded
/// P010 buffer to `VTPixelTransferSession` (it wants a `CVPixelBuffer`,
/// not a bare IOSurface).
pub fn extract_cvpixelbuffer_from_vt_frame(
    frame: &ffmpeg::frame::Video,
) -> Result<RetainedCVPixelBuffer> {
    let fmt = frame.format();
    if fmt != ffmpeg::format::Pixel::VIDEOTOOLBOX {
        return Err(Error::Ffmpeg(format!(
            "frame is not VideoToolbox-decoded (format = {fmt:?})"
        )));
    }
    let cv_pix_buf: CVPixelBufferRef = unsafe {
        let raw_frame = frame.as_ptr();
        (*raw_frame).data[3] as CVPixelBufferRef
    };
    if cv_pix_buf.is_null() {
        return Err(Error::Ffmpeg(
            "AVFrame::data[3] NULL (VT decoder produced no CVPixelBuffer)".into(),
        ));
    }
    // Get-Rule → CFRetain so we own a +1 the AVFrame reuse can't pull out.
    unsafe {
        CFRetain(cv_pix_buf as CFTypeRef);
        Ok(RetainedCVPixelBuffer::from_create_rule(cv_pix_buf))
    }
}

// ─── Metal texture wrapping (selector: newTextureWithDescriptor:iosurface:plane:) ──

/// Build a `metal::Texture` view over one plane of an IOSurface via
/// `MTLDevice.newTextureWithDescriptor:iosurface:plane:`. metal-rs 0.28
/// does not expose this selector, so we go through `objc::msg_send!`.
///
/// Returns `None` if Metal refuses the descriptor (unsupported pixel
/// format / device combo) — `msg_send!` would happily wrap nil as a
/// dangling `metal::Texture`, so we null-check first.
pub fn metal_texture_from_iosurface_plane(
    device: &metal::DeviceRef,
    iosurface: &RetainedIOSurface,
    plane: usize,
    pixel_format: metal::MTLPixelFormat,
    width: u32,
    height: u32,
) -> Option<metal::Texture> {
    let descriptor = metal::TextureDescriptor::new();
    descriptor.set_texture_type(metal::MTLTextureType::D2);
    descriptor.set_pixel_format(pixel_format);
    descriptor.set_width(width as u64);
    descriptor.set_height(height as u64);
    descriptor.set_mipmap_level_count(1);
    descriptor.set_sample_count(1);
    descriptor.set_array_length(1);
    // Apple Silicon unified memory — IOSurface-backed textures use Shared.
    descriptor.set_storage_mode(metal::MTLStorageMode::Shared);
    descriptor.set_usage(
        metal::MTLTextureUsage::ShaderRead | metal::MTLTextureUsage::ShaderWrite,
    );

    let raw_iosurface = iosurface.as_raw();
    let raw_tex: *mut objc::runtime::Object = unsafe {
        msg_send![
            device,
            newTextureWithDescriptor: &*descriptor
            iosurface: raw_iosurface
            plane: plane as u64
        ]
    };
    if raw_tex.is_null() { return None; }
    // The "new" Cocoa prefix means +1 retain. `from_ptr` wraps without
    // an extra retain — metal::Texture's Drop releases it.
    Some(unsafe { metal::Texture::from_ptr(raw_tex as _) })
}

// ─── wgpu-hal 29 objc2 bridge ─────────────────────────────────────────
//
// wgpu-hal 29 dropped metal-rs; its Metal backend is objc2-metal now. Our
// IOSurface→MTLTexture creation above stays in metal-rs (it never touches
// wgpu-hal), and we bridge to objc2 only at the two wgpu-hal boundary
// calls: pulling wgpu's MTLDevice out, and handing our MTLTexture in.
// metal-rs and objc2 wrap the *same* Obj-C `id`, so each bridge is a typed
// pointer reinterpret plus correct retain/release bookkeeping.

/// Clone wgpu's underlying Metal device as an objc2 retained handle.
/// `None` if the wgpu device isn't on the Metal backend.
///
/// The returned `Retained` owns a +1 on the shared `MTLDevice`; callers
/// borrow it as a metal-rs `&DeviceRef` (same `id`) and MUST keep the
/// `Retained` alive for the duration of that borrow.
fn metal_device_retained(
    device: &wgpu::Device,
) -> Option<Retained<ProtocolObject<dyn MTLDevice>>> {
    // SAFETY: `as_hal` hands out a guard that derefs to the hal Metal
    // `Device`; we immediately clone (retain) the device handle out of it,
    // so nothing dangles once the guard drops.
    unsafe {
        device
            .as_hal::<wgpu::hal::api::Metal>()
            .map(|hal_device| hal_device.raw_device().clone())
    }
}

/// Reinterpret a metal-rs `Texture` as the objc2 `MTLTexture` that
/// wgpu-hal 29's `Device::texture_from_raw` consumes. Adds one retain for
/// objc2's ownership; the metal-rs `Texture` is consumed and releases its
/// own retain on drop, leaving the returned handle as the sole owner.
///
/// # Safety
/// `tex` must wrap a live `MTLTexture` — it always does here, having come
/// straight from `newTextureWithDescriptor:iosurface:plane:`.
unsafe fn objc2_texture_from_metal(
    tex: metal::Texture,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    // metal-rs and objc2 are both thin pointers to the same Obj-C object,
    // so this is a pointer reinterpret, not a transmute of layout.
    let id = tex.as_ptr() as *mut ProtocolObject<dyn MTLTexture>;
    // +1 retain for objc2; `tex` drops at end of scope → its original +1
    // is released. Net: the object survives, owned solely by the result.
    unsafe { Retained::retain(id) }
}

/// One IOSurface plane wrapped as a `wgpu::Texture`. Holds a retain on
/// the surface so dropping this struct frees both cleanly.
pub struct IOSurfacePlaneTexture {
    pub surface: RetainedIOSurface,
    pub texture: wgpu::Texture,
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

/// Wrap a single IOSurface plane as a `wgpu::Texture`:
/// `IOSurface plane → MTLTexture → wgpu-hal Metal Texture → wgpu::Texture`.
///
/// # Safety
/// - `device` MUST be the wgpu device whose backend is Metal. We surface
///   the wrong-backend case as `Error::Wgpu("not Metal backend")`.
/// - `(plane, format)` must agree with the surface's actual plane layout.
///   Apple doesn't validate at texture-creation time; a mismatch silently
///   yields garbage pixel reads.
pub fn wgpu_texture_from_iosurface_plane(
    device: &wgpu::Device,
    surface: RetainedIOSurface,
    plane: usize,
    metal_format: metal::MTLPixelFormat,
    wgpu_format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    label: &str,
) -> Result<IOSurfacePlaneTexture> {
    // 1. Get wgpu's underlying Metal device (objc2 handle), then borrow it
    //    as a metal-rs DeviceRef for the metal-rs texture creator below —
    //    both wrap the same MTLDevice `id`. `objc2_device` owns the retain
    //    and must outlive the borrow, so keep it bound for the whole fn.
    let objc2_device = metal_device_retained(device).ok_or_else(|| Error::Wgpu(
        "wgpu device is not on the Metal backend (as_hal returned None)".into()
    ))?;
    let metal_device: &metal::DeviceRef = unsafe {
        metal::DeviceRef::from_ptr(
            Retained::as_ptr(&objc2_device) as *mut metal::MTLDevice,
        )
    };

    // 2. metal::Texture plane view via newTextureWithDescriptor:iosurface:plane:
    let metal_texture = metal_texture_from_iosurface_plane(
        metal_device, &surface, plane, metal_format, width, height,
    ).ok_or_else(|| Error::Wgpu(format!(
        "newTextureWithDescriptor:iosurface:plane: returned nil for plane {plane}, \
         format={metal_format:?}, {width}×{height}"
    )))?;

    // 3. Wrap as wgpu-hal Texture. wgpu-hal 29's Metal backend is objc2-
    //    based, so bridge the metal-rs Texture → objc2 MTLTexture first.
    let objc2_texture = unsafe { objc2_texture_from_metal(metal_texture) }
        .ok_or_else(|| Error::Wgpu(
            "failed to retain MTLTexture for the wgpu-hal handoff".into()
        ))?;
    let hal_texture = unsafe {
        <wgpu::hal::api::Metal as wgpu::hal::Api>::Device::texture_from_raw(
            objc2_texture,
            wgpu_format,
            MTLTextureType::Type2D,
            1, // array_layers
            1, // mip_levels
            wgpu::hal::CopyExtent { width, height, depth: 1 },
        )
    };

    // 4. Hand to wgpu. Descriptor must mirror the hal texture exactly.
    // STORAGE_BINDING only where the format allows it: R16/Rg16 are storage-
    // capable through TEXTURE_FORMAT_16BIT_NORM, which the Device requests;
    // R8Unorm/Rg8Unorm (8-bit NV12 planes) are not, and wgpu would reject the
    // descriptor. Every kernel only ever SAMPLES these planes anyway.
    let storage = !matches!(wgpu_format, wgpu::TextureFormat::R8Unorm | wgpu::TextureFormat::Rg8Unorm);
    let mut usage = wgpu::TextureUsages::COPY_SRC
        | wgpu::TextureUsages::COPY_DST
        | wgpu::TextureUsages::TEXTURE_BINDING;
    if storage { usage |= wgpu::TextureUsages::STORAGE_BINDING; }
    let wgpu_desc = wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage,
        view_formats: &[],
    };
    let texture = unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Metal>(hal_texture, &wgpu_desc)
    };

    Ok(IOSurfacePlaneTexture {
        surface, texture, width, height, format: wgpu_format,
    })
}

// ─── Encode-side: CVPixelBuffer creation ──────────────────────────────
//
// Phase 0.7.5.6 adds the *creation* side of the IOSurface/CVPixelBuffer
// bridge so the GPU can write the encoder's input frame directly. The
// existing path took an IOSurface from VideoToolbox's decoder and wrapped
// it for wgpu *consumption*; the new path creates an IOSurface, wraps it
// for wgpu *production*, and feeds the resulting CVPixelBuffer to
// VideoToolbox's encoder.
//
// Layout: single-plane 32BGRA (CoreVideo's "BGRA" fourcc =
// `kCVPixelFormatType_32BGRA`). VT encoder accepts this directly. We
// write to the IOSurface with channels swapped in the shader (the wgpu
// texture is viewed as Rgba8Unorm but the bytes land in B,G,R,A order),
// so VT reads correct colors. This avoids requiring the wgpu
// `BGRA8UNORM_STORAGE` feature, which not every Vulkan/DX12 adapter
// supports — keeps the code path uniform across backends.

/// RAII wrapper around a CVPixelBuffer. Owns +1 retain; `Drop` releases.
pub struct RetainedCVPixelBuffer {
    inner: NonNull<c_void>,
}

impl RetainedCVPixelBuffer {
    /// Take ownership of a CVPixelBuffer obtained via Create-Rule
    /// (e.g. `CVPixelBufferCreate`). The buffer is +1 retained on entry;
    /// `Drop` releases that retain.
    ///
    /// # Safety
    /// `pb` must be a valid CVPixelBufferRef with refcount ≥ 1, AND the
    /// caller must transfer their reference to us (Create-Rule). Calling
    /// this on a Get-Rule pointer would over-release.
    pub unsafe fn from_create_rule(pb: CVPixelBufferRef) -> Self {
        let inner = NonNull::new(pb).expect("RetainedCVPixelBuffer: NULL ref");
        Self { inner }
    }

    pub fn as_raw(&self) -> CVPixelBufferRef { self.inner.as_ptr() }
}

impl Drop for RetainedCVPixelBuffer {
    fn drop(&mut self) {
        unsafe { CFRelease(self.inner.as_ptr() as CFTypeRef); }
    }
}

// SAFETY: CVPixelBuffer is internally thread-safe; CFRetain/CFRelease
// are atomic.
unsafe impl Send for RetainedCVPixelBuffer {}
unsafe impl Sync for RetainedCVPixelBuffer {}

/// One IOSurface-backed BGRA CVPixelBuffer + a wgpu texture that aliases
/// its bytes. Writing to `wgpu_tex` writes through to the IOSurface;
/// after a `queue.submit() + device.poll(Wait)` the bytes are visible to
/// the VideoToolbox encoder via `pixel_buffer`.
///
/// Designed for one-shot per-frame allocation; for sustained throughput
/// add a CVPixelBufferPool layer on top (deferred — the per-frame
/// alloc is ~100 µs on Apple Silicon which is well under the budget at
/// 30 fps).
pub struct EncodePixelBuffer {
    pub pixel_buffer: RetainedCVPixelBuffer,
    /// Held to keep the IOSurface alive past the CVPixelBuffer's own
    /// retain — defensive in case anything ever releases the
    /// CVPixelBuffer before the encoder is done with the IOSurface.
    pub iosurface: RetainedIOSurface,
    pub wgpu_tex: wgpu::Texture,
    pub width: u32,
    pub height: u32,
}

/// Create a new IOSurface-backed BGRA CVPixelBuffer of the given size
/// and wrap its bytes as a wgpu::Texture (viewed as Rgba8Unorm — see
/// the module note on the channel swap).
///
/// Returns `Err` if:
/// - `CVPixelBufferCreate` fails (non-zero CVReturn).
/// - The pixel buffer isn't IOSurface-backed (shouldn't happen with the
///   attributes we pass, but we check defensively).
/// - The wgpu device isn't on the Metal backend.
pub fn create_bgra_encode_buffer(
    device: &wgpu::Device,
    width: u32, height: u32,
) -> Result<EncodePixelBuffer> {
    // Pass NULL attrs but with an empty CFDictionary holding only the
    // kCVPixelBufferIOSurfacePropertiesKey: an empty IOSurface props
    // dict triggers IOSurface backing with default attributes. Building
    // a real CFDictionary from Rust without the `core-foundation` crate
    // wrangling helpers is verbose, so we build a tiny one inline.
    let attrs = unsafe { build_iosurface_attrs() };

    let mut pb: CVPixelBufferRef = std::ptr::null_mut();
    let ret = unsafe {
        CVPixelBufferCreate(
            std::ptr::null(),         // default allocator
            width as usize,
            height as usize,
            K_CV_PIXEL_FORMAT_TYPE_32BGRA,
            attrs as CFDictionaryRef,
            &mut pb,
        )
    };
    // Release the attrs dict — CVPixelBufferCreate retained what it needed.
    unsafe { CFRelease(attrs as CFTypeRef); }
    if ret != 0 || pb.is_null() {
        return Err(Error::Wgpu(format!(
            "CVPixelBufferCreate returned {ret} (pb={:?})", pb
        )));
    }
    let pixel_buffer = unsafe { RetainedCVPixelBuffer::from_create_rule(pb) };

    // Extract IOSurface (Get-Rule → CFRetain to keep it alive).
    let raw_iosurface = unsafe { CVPixelBufferGetIOSurface(pixel_buffer.as_raw()) };
    if raw_iosurface.is_null() {
        return Err(Error::Wgpu(
            "fresh CVPixelBuffer has no IOSurface backing (attrs ignored?)".into()
        ));
    }
    let iosurface = unsafe { RetainedIOSurface::retain(raw_iosurface) };

    // Sanity-check geometry — BGRA is single-plane, so use the
    // non-plane accessors (IOSurfaceGetWidth, not GetWidthOfPlane).
    let surf_w = unsafe { IOSurfaceGetWidth(iosurface.as_raw()) } as u32;
    let surf_h = unsafe { IOSurfaceGetHeight(iosurface.as_raw()) } as u32;
    if surf_w != width || surf_h != height {
        return Err(Error::Wgpu(format!(
            "IOSurface geometry mismatch: expected {width}×{height}, got {surf_w}×{surf_h}"
        )));
    }

    // Wrap as wgpu::Texture, viewed as Rgba8Unorm.
    // BGRA IOSurface bytes are interpreted as RGBA from the shader's
    // perspective: a Metal sample of (b,g,r,a) bytes via the Rgba8Unorm
    // view returns (b,g,r,a) as (r,g,b,a) — the channel swap is
    // baked into how we WRITE in the shader, not how the encoder reads.
    let metal_format = metal::MTLPixelFormat::RGBA8Unorm;
    let wgpu_format = wgpu::TextureFormat::Rgba8Unorm;

    // For a single-plane BGRA buffer, the "plane index" is 0 even though
    // IOSurfaceGetPlaneCount returns 0 (non-planar surfaces). Metal's
    // newTextureWithDescriptor:iosurface:plane: accepts plane=0 for
    // non-planar surfaces — that's the documented contract.
    let objc2_device = metal_device_retained(device).ok_or_else(|| Error::Wgpu(
        "wgpu device is not on the Metal backend (as_hal returned None)".into()
    ))?;
    let metal_device: &metal::DeviceRef = unsafe {
        metal::DeviceRef::from_ptr(
            Retained::as_ptr(&objc2_device) as *mut metal::MTLDevice,
        )
    };

    let metal_tex = metal_texture_from_iosurface_plane(
        metal_device, &iosurface, 0, metal_format, width, height,
    ).ok_or_else(|| Error::Wgpu(format!(
        "newTextureWithDescriptor:iosurface:plane:0 returned nil for BGRA {width}×{height}"
    )))?;

    // Bridge metal-rs Texture → objc2 MTLTexture for wgpu-hal 29.
    let objc2_texture = unsafe { objc2_texture_from_metal(metal_tex) }
        .ok_or_else(|| Error::Wgpu(
            "failed to retain MTLTexture for the wgpu-hal handoff".into()
        ))?;
    let hal_texture = unsafe {
        <wgpu::hal::api::Metal as wgpu::hal::Api>::Device::texture_from_raw(
            objc2_texture,
            wgpu_format,
            MTLTextureType::Type2D,
            1, 1,
            wgpu::hal::CopyExtent { width, height, depth: 1 },
        )
    };

    let wgpu_desc = wgpu::TextureDescriptor {
        label: Some("encode_pb_bgra"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
             | wgpu::TextureUsages::STORAGE_BINDING
             | wgpu::TextureUsages::COPY_SRC
             | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    };
    let wgpu_tex = unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Metal>(hal_texture, &wgpu_desc)
    };

    Ok(EncodePixelBuffer {
        pixel_buffer, iosurface, wgpu_tex, width, height,
    })
}

// ─── P010 encode buffer (10-bit semi-planar YUV) ───────────────────
//
// FourCC `x420` = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange.
// Plane 0: Y, 16-bit per sample, top 10 bits used, full resolution.
// Plane 1: UV interleaved, 16-bit per sample-pair, half resolution.
// VT's hevc_videotoolbox accepts this as sw_format=P010LE for Main10
// encode — no swscale, no CPU bounce.
//
// (First attempt used 'xv02' which is wrong — VT returned
// kCVReturnInvalidPixelFormat (-6680). Apple's CoreVideo header
// CVPixelBuffer.h defines this as 'x420'.)
const K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR_10_BIPLANAR_VIDEORANGE: u32 =
    u32::from_be_bytes(*b"x420");

/// P010-format encode pixel buffer: the GPU writes both planes (Y at
/// full res, UV at half res) directly into the IOSurface, then VT
/// reads it for Main10 encode. End-to-end 10-bit with no CPU bandwidth
/// on the encode side.
pub struct EncodePixelBufferP010 {
    pub pixel_buffer: RetainedCVPixelBuffer,
    pub iosurface: RetainedIOSurface,
    /// Y plane wgpu texture: R16Unorm, `(width, height)`.
    pub y_tex: wgpu::Texture,
    /// UV plane wgpu texture: Rg16Unorm, interleaved U and V.
    /// P010 (`create_p010_encode_buffer*`): `(width/2, height/2)`.
    /// P210 (`create_p210_encode_buffer`): `(width/2, height)` — full
    /// vertical chroma for the ProRes-VT 4:2:2 feed.
    /// P410 (`create_p410_encode_buffer`): `(width, height)`, for ProRes
    /// 4444.
    pub uv_tex: wgpu::Texture,
    pub width: u32,
    pub height: u32,
}

/// Full-range counterpart of the video-range P010 fourcc, for sources that
/// decode full-range (`color_range=pc`, e.g. GoPro `.360`).
const K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR_10_BIPLANAR_FULLRANGE: u32 =
    u32::from_be_bytes(*b"xf20");

/// Pixel-format type (fourcc) of a `CVPixelBuffer`. The zero-copy denoiser
/// uses it to match the denoised output buffer's range to its source.
pub fn cvpixelbuffer_pixel_format(pb: CVPixelBufferRef) -> u32 {
    unsafe { CVPixelBufferGetPixelFormatType(pb) }
}

/// Map a decoded P010 source format to the matching encode-buffer format so
/// the denoise round-trip is range-symmetric (full→full, video→video).
/// Falls back to video-range for anything unexpected.
pub fn p010_format_for_source(src_fmt: u32) -> u32 {
    if src_fmt == K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR_10_BIPLANAR_FULLRANGE {
        K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR_10_BIPLANAR_FULLRANGE
    } else {
        K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR_10_BIPLANAR_VIDEORANGE
    }
}

/// Create an IOSurface-backed P010 CVPixelBuffer (video-range) and wrap each
/// plane as a wgpu storage texture. `width` and `height` must be even (the
/// UV plane is half-res so odd sizes won't divide cleanly).
pub fn create_p010_encode_buffer(
    device: &wgpu::Device,
    width: u32, height: u32,
) -> Result<EncodePixelBufferP010> {
    create_p010_encode_buffer_fmt(
        device, width, height,
        K_CV_PIXEL_FORMAT_TYPE_420_YPCBCR_10_BIPLANAR_VIDEORANGE,
    )
}

/// Like [`create_p010_encode_buffer`] but with an explicit P010 fourcc
/// (`x420` video-range / `xf20` full-range), so a denoised output buffer can
/// match its source's range.
pub fn create_p010_encode_buffer_fmt(
    device: &wgpu::Device,
    width: u32, height: u32,
    pixel_format: u32,
) -> Result<EncodePixelBufferP010> {
    if width % 2 != 0 || height % 2 != 0 {
        return Err(Error::Wgpu(format!(
            "P010 encode buffer requires even dimensions, got {width}×{height}"
        )));
    }
    let attrs = unsafe { build_iosurface_attrs() };
    let mut pb: CVPixelBufferRef = std::ptr::null_mut();
    let ret = unsafe {
        CVPixelBufferCreate(
            std::ptr::null(),
            width as usize,
            height as usize,
            pixel_format,
            attrs as CFDictionaryRef,
            &mut pb,
        )
    };
    unsafe { CFRelease(attrs as CFTypeRef); }
    if ret != 0 || pb.is_null() {
        return Err(Error::Wgpu(format!(
            "CVPixelBufferCreate P010 returned {ret} (pb={:?})", pb
        )));
    }
    let pixel_buffer = unsafe { RetainedCVPixelBuffer::from_create_rule(pb) };
    let raw_io = unsafe { CVPixelBufferGetIOSurface(pixel_buffer.as_raw()) };
    if raw_io.is_null() {
        return Err(Error::Wgpu(
            "P010 CVPixelBuffer has no IOSurface backing".into()
        ));
    }
    let iosurface = unsafe { RetainedIOSurface::retain(raw_io) };

    // Sanity: plane count should be 2.
    let plane_count = unsafe { IOSurfaceGetPlaneCount(iosurface.as_raw()) };
    if plane_count < 2 {
        return Err(Error::Wgpu(format!(
            "P010 IOSurface has {plane_count} planes, expected 2"
        )));
    }
    let p0_w = iosurface.plane_width(0) as u32;
    let p0_h = iosurface.plane_height(0) as u32;
    let p1_w = iosurface.plane_width(1) as u32;
    let p1_h = iosurface.plane_height(1) as u32;
    if p0_w != width || p0_h != height
        || p1_w != width / 2 || p1_h != height / 2
    {
        return Err(Error::Wgpu(format!(
            "P010 plane geometry mismatch: Y={p0_w}×{p0_h} (expect {width}×{height}), \
             UV={p1_w}×{p1_h} (expect {}×{})", width / 2, height / 2
        )));
    }

    // Wrap each plane as a wgpu texture via the existing
    // wgpu_texture_from_iosurface_plane helper. The planes are
    // separate wgpu textures that share the same IOSurface backing.
    let y_plane = wgpu_texture_from_iosurface_plane(
        device, iosurface.clone(), 0,
        metal::MTLPixelFormat::R16Unorm,
        wgpu::TextureFormat::R16Unorm,
        width, height, "p010_y_plane",
    )?;
    let uv_plane = wgpu_texture_from_iosurface_plane(
        device, iosurface.clone(), 1,
        metal::MTLPixelFormat::RG16Unorm,
        wgpu::TextureFormat::Rg16Unorm,
        width / 2, height / 2, "p010_uv_plane",
    )?;

    Ok(EncodePixelBufferP010 {
        pixel_buffer, iosurface,
        y_tex: y_plane.texture,
        uv_tex: uv_plane.texture,
        width, height,
    })
}

// ─── P210 encode buffer (10-bit semi-planar 4:2:2) ─────────────────
//
// FourCC `x422` = kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange.
// Same biplanar layout as P010 but the UV plane keeps FULL vertical
// resolution (chroma is only halved horizontally). Used to feed the
// VideoToolbox hardware ProRes encoder true 4:2:2 chroma — ProRes is a
// ≥4:2:2 codec, and a P010 feed would decimate chroma to 4:2:0 before
// the encode (VT would merely up-convert it back to nominal 4:2:2).
const K_CV_PIXEL_FORMAT_TYPE_422_YPCBCR_10_BIPLANAR_VIDEORANGE: u32 =
    u32::from_be_bytes(*b"x422");

/// Create an IOSurface-backed **P210** CVPixelBuffer (video-range 4:2:2)
/// and wrap each plane as a wgpu storage texture. Returned in the same
/// [`EncodePixelBufferP010`] carrier the P010 path uses — the only
/// difference is the UV plane texture is `(width/2, height)` (full
/// vertical chroma). `width` must be even.
pub fn create_p210_encode_buffer(
    device: &wgpu::Device,
    width: u32, height: u32,
) -> Result<EncodePixelBufferP010> {
    if width % 2 != 0 {
        return Err(Error::Wgpu(format!(
            "P210 encode buffer requires an even width, got {width}×{height}"
        )));
    }
    let attrs = unsafe { build_iosurface_attrs() };
    let mut pb: CVPixelBufferRef = std::ptr::null_mut();
    let ret = unsafe {
        CVPixelBufferCreate(
            std::ptr::null(),
            width as usize,
            height as usize,
            K_CV_PIXEL_FORMAT_TYPE_422_YPCBCR_10_BIPLANAR_VIDEORANGE,
            attrs as CFDictionaryRef,
            &mut pb,
        )
    };
    unsafe { CFRelease(attrs as CFTypeRef); }
    if ret != 0 || pb.is_null() {
        return Err(Error::Wgpu(format!(
            "CVPixelBufferCreate P210 returned {ret} (pb={:?})", pb
        )));
    }
    let pixel_buffer = unsafe { RetainedCVPixelBuffer::from_create_rule(pb) };
    let raw_io = unsafe { CVPixelBufferGetIOSurface(pixel_buffer.as_raw()) };
    if raw_io.is_null() {
        return Err(Error::Wgpu(
            "P210 CVPixelBuffer has no IOSurface backing".into()
        ));
    }
    let iosurface = unsafe { RetainedIOSurface::retain(raw_io) };

    let plane_count = unsafe { IOSurfaceGetPlaneCount(iosurface.as_raw()) };
    if plane_count < 2 {
        return Err(Error::Wgpu(format!(
            "P210 IOSurface has {plane_count} planes, expected 2"
        )));
    }
    let p0_w = iosurface.plane_width(0) as u32;
    let p0_h = iosurface.plane_height(0) as u32;
    let p1_w = iosurface.plane_width(1) as u32;
    let p1_h = iosurface.plane_height(1) as u32;
    if p0_w != width || p0_h != height
        || p1_w != width / 2 || p1_h != height
    {
        return Err(Error::Wgpu(format!(
            "P210 plane geometry mismatch: Y={p0_w}×{p0_h} (expect {width}×{height}), \
             UV={p1_w}×{p1_h} (expect {}×{height})", width / 2
        )));
    }

    let y_plane = wgpu_texture_from_iosurface_plane(
        device, iosurface.clone(), 0,
        metal::MTLPixelFormat::R16Unorm,
        wgpu::TextureFormat::R16Unorm,
        width, height, "p210_y_plane",
    )?;
    let uv_plane = wgpu_texture_from_iosurface_plane(
        device, iosurface.clone(), 1,
        metal::MTLPixelFormat::RG16Unorm,
        wgpu::TextureFormat::Rg16Unorm,
        width / 2, height, "p210_uv_plane",
    )?;

    Ok(EncodePixelBufferP010 {
        pixel_buffer, iosurface,
        y_tex: y_plane.texture,
        uv_tex: uv_plane.texture,
        width, height,
    })
}

// ─── P410 encode buffer (10-bit semi-planar 4:4:4) ─────────────────
//
// FourCC `x444` = kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange.
// The same two planes again, the UV plane at the FULL size of the frame:
// a Cb/Cr pair for every pixel. What VideoToolbox's ProRes encoder is fed
// for ProRes 4444: from a P210 surface it writes a 4:4:4 stream whose
// colour has the resolution of 4:2:2 (and an alpha channel besides, which
// it does not write from this one).
const K_CV_PIXEL_FORMAT_TYPE_444_YPCBCR_10_BIPLANAR_VIDEORANGE: u32 =
    u32::from_be_bytes(*b"x444");

/// Create an IOSurface-backed **P410** CVPixelBuffer (video-range 4:4:4)
/// and wrap each plane as a wgpu storage texture, in the carrier the P010
/// and P210 paths use: the UV plane texture is `(width, height)`.
pub fn create_p410_encode_buffer(
    device: &wgpu::Device,
    width: u32, height: u32,
) -> Result<EncodePixelBufferP010> {
    let attrs = unsafe { build_iosurface_attrs() };
    let mut pb: CVPixelBufferRef = std::ptr::null_mut();
    let ret = unsafe {
        CVPixelBufferCreate(
            std::ptr::null(),
            width as usize,
            height as usize,
            K_CV_PIXEL_FORMAT_TYPE_444_YPCBCR_10_BIPLANAR_VIDEORANGE,
            attrs as CFDictionaryRef,
            &mut pb,
        )
    };
    unsafe { CFRelease(attrs as CFTypeRef); }
    if ret != 0 || pb.is_null() {
        return Err(Error::Wgpu(format!(
            "CVPixelBufferCreate P410 returned {ret} (pb={:?})", pb
        )));
    }
    let pixel_buffer = unsafe { RetainedCVPixelBuffer::from_create_rule(pb) };
    let raw_io = unsafe { CVPixelBufferGetIOSurface(pixel_buffer.as_raw()) };
    if raw_io.is_null() {
        return Err(Error::Wgpu(
            "P410 CVPixelBuffer has no IOSurface backing".into()
        ));
    }
    let iosurface = unsafe { RetainedIOSurface::retain(raw_io) };

    let plane_count = unsafe { IOSurfaceGetPlaneCount(iosurface.as_raw()) };
    if plane_count < 2 {
        return Err(Error::Wgpu(format!(
            "P410 IOSurface has {plane_count} planes, expected 2"
        )));
    }
    let p0_w = iosurface.plane_width(0) as u32;
    let p0_h = iosurface.plane_height(0) as u32;
    let p1_w = iosurface.plane_width(1) as u32;
    let p1_h = iosurface.plane_height(1) as u32;
    if p0_w != width || p0_h != height || p1_w != width || p1_h != height {
        return Err(Error::Wgpu(format!(
            "P410 plane geometry mismatch: Y={p0_w}×{p0_h}, UV={p1_w}×{p1_h} (expect {width}×{height} for both)"
        )));
    }

    let y_plane = wgpu_texture_from_iosurface_plane(
        device, iosurface.clone(), 0,
        metal::MTLPixelFormat::R16Unorm,
        wgpu::TextureFormat::R16Unorm,
        width, height, "p410_y_plane",
    )?;
    let uv_plane = wgpu_texture_from_iosurface_plane(
        device, iosurface.clone(), 1,
        metal::MTLPixelFormat::RG16Unorm,
        wgpu::TextureFormat::Rg16Unorm,
        width, height, "p410_uv_plane",
    )?;

    Ok(EncodePixelBufferP010 {
        pixel_buffer, iosurface,
        y_tex: y_plane.texture,
        uv_tex: uv_plane.texture,
        width, height,
    })
}

/// A 10-bit encode surface (video range) whose chroma plane is laid out as
/// `chroma` says: [`create_p010_encode_buffer`],
/// [`create_p210_encode_buffer`] or [`create_p410_encode_buffer`].
pub fn create_wide_encode_buffer(
    device: &wgpu::Device,
    width: u32, height: u32,
    chroma: crate::gpu::SurfaceChroma,
) -> Result<EncodePixelBufferP010> {
    match chroma {
        crate::gpu::SurfaceChroma::P010 => create_p010_encode_buffer(device, width, height),
        crate::gpu::SurfaceChroma::P210 => create_p210_encode_buffer(device, width, height),
        crate::gpu::SurfaceChroma::P410 => create_p410_encode_buffer(device, width, height),
    }
}

impl Clone for RetainedIOSurface {
    fn clone(&self) -> Self {
        unsafe { Self::retain(self.as_raw()) }
    }
}

/// Build a tiny CFDictionary `{ kCVPixelBufferIOSurfacePropertiesKey: {} }`
/// to pass to `CVPixelBufferCreate`. The presence of the key (with any
/// value, even an empty dict) triggers IOSurface backing. Using
/// `core-foundation`'s typed builders for one key is overkill; we go
/// raw FFI through `CFDictionaryCreate` with a single (key, value) pair.
///
/// Returns a `+1` retained CFDictionaryRef; caller must `CFRelease`.
unsafe fn build_iosurface_attrs() -> *const c_void {
    // Constants from CoreVideo.framework headers. Linked weakly because
    // they're CFStringRef globals, not regular C symbols — we declare
    // them in the `extern` block and link the framework.
    extern "C" {
        static kCVPixelBufferIOSurfacePropertiesKey: CFTypeRef;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> *const c_void;

        // kCFTypeDictionaryKeyCallBacks / kCFTypeDictionaryValueCallBacks
        // — predefined callback structs for retaining CFType keys/values.
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
    }

    // Empty inner dict for IOSurface properties (use defaults).
    let inner_keys = std::ptr::null::<*const c_void>();
    let inner_vals = std::ptr::null::<*const c_void>();
    let inner = CFDictionaryCreate(
        std::ptr::null(),
        inner_keys, inner_vals, 0,
        &kCFTypeDictionaryKeyCallBacks as *const _ as *const c_void,
        &kCFTypeDictionaryValueCallBacks as *const _ as *const c_void,
    );

    // Outer dict: { kCVPixelBufferIOSurfacePropertiesKey: <inner> }.
    let key = kCVPixelBufferIOSurfacePropertiesKey;
    let val: *const c_void = inner;
    let outer = CFDictionaryCreate(
        std::ptr::null(),
        &key as *const _ as *const *const c_void,
        &val as *const _ as *const *const c_void,
        1,
        &kCFTypeDictionaryKeyCallBacks as *const _ as *const c_void,
        &kCFTypeDictionaryValueCallBacks as *const _ as *const c_void,
    );

    // The outer dict retains the inner via the callbacks; release our
    // local +1 on the inner.
    CFRelease(inner as CFTypeRef);
    outer
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify the CFRetain / CFRelease FFI is linked and balanced.
    /// A `CFNumber` is the simplest CFType we can reach without a
    /// Metal device.
    #[test]
    fn cfretain_cfrelease_link() {
        use core_foundation::base::TCFType;
        use core_foundation::number::CFNumber;
        let n = CFNumber::from(42i32);
        let raw = n.as_concrete_TypeRef() as CFTypeRef;
        // Retain → release; if our signatures were wrong this would
        // either fail to link or crash on the imbalance.
        unsafe {
            let _ = CFRetain(raw);
            CFRelease(raw);
        }
    }
}
