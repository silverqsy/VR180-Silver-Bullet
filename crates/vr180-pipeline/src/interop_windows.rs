//! D3D11 (NVDEC / D3D11VA decode output) ↔ Vulkan (wgpu) zero-copy interop.
//!
//! On Windows, ffmpeg's `d3d11va` hwaccel leaves the decoded HEVC frame in a
//! GPU-resident `ID3D11Texture2D` (NV12 / P010). To project it without the
//! GPU→CPU→GPU round-trip the current path pays, we import that texture into
//! wgpu's Vulkan device and feed it straight to the `fisheye_p010_*` shaders
//! — the Windows analogue of the macOS IOSurface path in `interop_macos`.
//!
//! This is feasible on **wgpu 29**: its Vulkan backend auto-enables
//! `VK_KHR_external_memory_win32` when the adapter supports it (verified on
//! the RTX 4090), and exposes `Device::raw_device()` via the `as_hal` escape.
//!
//! ## Technique (standard, well-documented; original MIT implementation —
//! ## NOT derived from any GPL source such as Gyroflow)
//! 1. D3D11 side (ffmpeg's decode device, background thread):
//!    - The decoder hands back `AV_PIX_FMT_D3D11`: `frame.data[0]` is the
//!      `ID3D11Texture2D` (a DPB **array**), `frame.data[1]` the array slice.
//!    - `CopySubresourceRegion` that slice into a single-subresource texture
//!      created with `D3D11_RESOURCE_MISC_SHARED_NTHANDLE | ..._KEYEDMUTEX`.
//!    - `CreateSharedHandle` → an NT `HANDLE`.
//! 2. Vulkan side (wgpu device, main thread):
//!    - `vkGetMemoryWin32HandlePropertiesKHR` → memory type bits.
//!    - `vkCreateImage` with `VkExternalMemoryImageCreateInfo`
//!      (D3D11_TEXTURE handle type), P010 → `G10X6_B10X6R10X6_2PLANE_420`.
//!    - `vkAllocateMemory` with `VkImportMemoryWin32HandleInfoKHR` +
//!      `VkMemoryDedicatedAllocateInfo`, bind, then
//!      `wgpu_hal::vulkan::Device::texture_from_raw(.., TextureMemory::External)`
//!      → `Device::create_texture_from_hal::<Vulkan>()`.
//!    - Per-plane views (`TextureAspect::Plane0/1`) feed the existing
//!      plane-sourced builds of the projection kernel.
//! 3. Sync: `IDXGIKeyedMutex` acquire/release across the two devices, mirrored
//!    on the Vulkan submit via `VkWin32KeyedMutexAcquireReleaseInfoKHR`.
//!
//! Status: foundation (the wgpu→Vulkan escape) is implemented and verified
//! below; the D3D11-share + Vulkan-import steps are built on top of it.

use ash::vk;
use wgpu::hal::api::Vulkan;

use windows::core::Interface;
use windows::Win32::Foundation::{CloseHandle, GENERIC_ALL, HANDLE, HMODULE, LUID};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_RESOURCE_MISC_SHARED,
    D3D11_RESOURCE_MISC_SHARED_NTHANDLE, D3D11_SDK_VERSION, D3D11_SUBRESOURCE_DATA,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4, IDXGIResource1};

/// Borrow the raw `ash::Device` backing a wgpu device, if wgpu is running on
/// the Vulkan backend. The returned `ash::Device` is a cheap clonable handle
/// (it does not own the underlying `VkDevice`; wgpu still owns its lifetime).
///
/// # Safety
/// The caller must not destroy the `VkDevice` or use it after the wgpu device
/// is dropped. We only ever use it to create/import resources that wgpu then
/// takes ownership of via `create_texture_from_hal`.
pub fn vulkan_raw_device(device: &wgpu::Device) -> Option<ash::Device> {
    // SAFETY: we only read the raw device handle and clone the ash wrapper;
    // we uphold wgpu-hal's invariant of not outliving the wgpu device.
    unsafe {
        device
            .as_hal::<Vulkan>()
            .map(|hal_device| hal_device.raw_device().clone())
    }
}

/// True if the given wgpu device is backed by the Vulkan HAL (a precondition
/// for the D3D11→Vulkan import path). On a DX12/GL/Metal wgpu device the
/// zero-copy import is unavailable and callers fall back to the CPU path.
pub fn is_vulkan_backend(device: &wgpu::Device) -> bool {
    // SAFETY: read-only probe of the active HAL backend.
    unsafe { device.as_hal::<Vulkan>().is_some() }
}

/// Raw Vulkan handles + the external-memory device-extension loader, pulled
/// from a wgpu adapter+device (Vulkan backend) — everything the D3D11→Vulkan
/// import path needs. The `ash::Instance`/`ash::Device` are clonable handles
/// that share wgpu's underlying `VkInstance`/`VkDevice`; we never destroy
/// them (wgpu owns their lifetime).
pub struct VulkanImportCtx {
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    /// `VK_KHR_external_memory_win32` device fns
    /// (`vkGetMemoryWin32HandlePropertiesKHR`). wgpu-hal 29 enables the
    /// extension automatically when the adapter supports it.
    pub ext_mem_win32: ash::khr::external_memory_win32::Device,
}

impl VulkanImportCtx {
    /// Extract from a wgpu adapter + device. Returns `None` if wgpu isn't on
    /// the Vulkan backend (DX12/GL/Metal), in which case the zero-copy import
    /// is unavailable and the caller falls back to the CPU path.
    pub fn from_wgpu(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Option<Self> {
        // SAFETY: we only read handles and clone the ash wrappers; the
        // handles must not outlive the wgpu device, which the caller keeps
        // alive for the duration of any import built on this context.
        unsafe {
            let (instance, physical_device) = {
                let hal_adapter = adapter.as_hal::<Vulkan>()?;
                (
                    hal_adapter.shared_instance().raw_instance().clone(),
                    hal_adapter.raw_physical_device(),
                )
            };
            let ash_device = {
                let hal_device = device.as_hal::<Vulkan>()?;
                hal_device.raw_device().clone()
            };
            let ext_mem_win32 =
                ash::khr::external_memory_win32::Device::new(&instance, &ash_device);
            // No adapter check here any more. The d3d11va decoder is now
            // created ON the adapter this context reports
            // (`vulkan_device_luid` → `decode::enable_d3d11va_decode_on_adapter`),
            // so a hybrid machine gets a MATCHING decoder and keeps the fast
            // path, instead of the context refusing itself and dropping every
            // hybrid box to the portable path. The iterators still decline
            // when the LUID is unavailable or the adapter cannot be resolved.
            let ctx = Self {
                instance,
                physical_device,
                device: ash_device,
                ext_mem_win32,
            };
            // A context is handed out only where the import it is for works:
            // every caller reads `None` as "decode to memory instead", which
            // is a working path, and a failure found later (at the first
            // frame) has none left.
            ctx.import_works(device).ok().map(|()| ctx)
        }
    }

    /// Whether this GPU's Vulkan driver takes a shared D3D11 texture: the
    /// extension is there and a small texture, made on the same adapter as
    /// a decoder's would be, imports. Tried once per adapter and kept. `Err`
    /// says why not (logged once, and kept as the reason hardware decode was
    /// declined, which the export bar shows).
    ///
    /// `VR180_NO_D3D11_IMPORT` answers no: a diagnostic, to take the paths a
    /// machine whose driver refuses the import takes.
    fn import_works(&self, wgpu_device: &wgpu::Device) -> std::result::Result<(), String> {
        static ANSWERS: std::sync::Mutex<Vec<([u8; 8], std::result::Result<(), String>)>> = std::sync::Mutex::new(Vec::new());
        let luid = vulkan_device_luid(self).ok_or_else(|| "the GPU reports no adapter identifier".to_owned())?;
        let mut answers = ANSWERS.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, answer)) = answers.iter().find(|(l, _)| *l == luid) {
            return answer.clone();
        }
        let answer = self.try_import(wgpu_device, luid);
        match &answer {
            Ok(()) => tracing::info!("zero-copy decode: this GPU's Vulkan driver takes a shared D3D11 texture"),
            Err(why) => {
                tracing::warn!("zero-copy decode off on this GPU ({why}): frames are decoded to memory");
                set_decline(Some(format!("this GPU's driver does not share decoded frames with the renderer ({why})")));
            }
        }
        answers.push((luid, answer.clone()));
        answer
    }

    fn try_import(&self, wgpu_device: &wgpu::Device, luid: [u8; 8]) -> std::result::Result<(), String> {
        if std::env::var_os("VR180_NO_D3D11_IMPORT").is_some() {
            return Err("switched off (VR180_NO_D3D11_IMPORT)".into());
        }
        // The extension's functions are loaded from the device: calling one
        // the device does not have is a call into nothing.
        // SAFETY: a plain property query on handles wgpu keeps alive.
        let extensions = unsafe { self.instance.enumerate_device_extension_properties(self.physical_device) }
            .map_err(|e| format!("its Vulkan extensions cannot be listed: {e}"))?;
        let wanted = ash::khr::external_memory_win32::NAME;
        if !extensions.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == wanted)) {
            return Err("its Vulkan driver has no VK_KHR_external_memory_win32".into());
        }
        // The texture a decoded eye is handed over in (`P010Converter::convert`).
        const SIDE: u32 = 64;
        let shared = create_shared_texture(luid, SIDE, SIDE, DXGI_FORMAT_R16G16B16A16_UNORM, true, None)
            .map_err(|e| format!("no shared D3D11 texture on its adapter: {e}"))?;
        // SAFETY: `shared.handle` is a live NT handle of an RGBA16 texture of
        // that size on this context's adapter.
        let imported = unsafe {
            import_d3d11_handle_to_wgpu(
                wgpu_device, self, shared.handle, SIDE, SIDE,
                wgpu::TextureFormat::Rgba16Unorm, vk::Format::R16G16B16A16_UNORM,
            )
        };
        imported.map(|_| ()).map_err(|e| format!("a test import was refused: {e}"))
    }
}

impl std::fmt::Debug for VulkanImportCtx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanImportCtx")
            .field("physical_device", &self.physical_device)
            .finish_non_exhaustive()
    }
}

/// Query the 8-byte adapter LUID of the wgpu Vulkan device. Cross-API memory
/// sharing requires the D3D11 device to sit on the *same* physical adapter,
/// which we match by this LUID.
pub fn vulkan_device_luid(ctx: &VulkanImportCtx) -> Option<[u8; 8]> {
    // SAFETY: standard Vulkan 1.1 property query; `id_props` is filled via the
    // pNext chain before `props2` (which borrows it) is dropped.
    unsafe {
        let mut id_props = vk::PhysicalDeviceIDProperties::default();
        {
            let mut props2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
            ctx.instance
                .get_physical_device_properties2(ctx.physical_device, &mut props2);
        }
        (id_props.device_luid_valid == vk::TRUE).then_some(id_props.device_luid)
    }
}

/// A D3D11 texture shared out as an NT handle, ready to import into Vulkan.
/// Holds the owning device/context alive (the handle and texture stay valid
/// while this struct lives).
pub struct D3d11SharedTexture {
    pub device: ID3D11Device,
    pub context: ID3D11DeviceContext,
    pub texture: ID3D11Texture2D,
    pub handle: HANDLE,
    pub width: u32,
    pub height: u32,
}

impl std::fmt::Debug for D3d11SharedTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3d11SharedTexture")
            .field("handle", &self.handle.0)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl D3d11SharedTexture {
    /// Block until the GPU has finished producing this texture's contents
    /// (the convert/copy that wrote it). Call this AFTER submitting all the
    /// work for a frame so the two eyes' GPU work overlaps, and BEFORE the
    /// importing thread reads the shared handle. Runs on the decode worker
    /// thread (never wgpu/main), so blocking here is safe.
    ///
    /// # Safety
    /// `device`/`context` must still be live (they are, as long as `self` is).
    pub unsafe fn wait_gpu_idle(&self) {
        d3d11_wait_gpu_idle(&self.device, &self.context);
    }
}

impl Drop for D3d11SharedTexture {
    fn drop(&mut self) {
        // Close the NT handle exactly once. A successful Vulkan import dup'd its
        // own reference to the underlying resource, so the imported memory is
        // unaffected; the D3D11 texture/device/context COM refs are released by
        // their own `Drop`. `import_d3d11_handle_to_wgpu` never closes the handle,
        // so there's no double-close. A null handle (never created) is skipped.
        if !self.handle.is_invalid() {
            // SAFETY: `handle` is a valid NT handle we created via
            // `CreateSharedHandle` and have not closed yet.
            unsafe { let _ = CloseHandle(self.handle); }
        }
    }
}

/// Create an `RGBA8` D3D11 texture on the adapter identified by `luid`,
/// initialised with `rgba` (`w*h*4` bytes), shared as an NT handle. Used by
/// the interop smoke test to validate the D3D11→Vulkan path with known
/// pixels; the real path reuses the same share/handle technique on ffmpeg's
/// d3d11va decode texture.
pub fn create_d3d11_test_texture(
    luid: [u8; 8],
    w: u32,
    h: u32,
    rgba: &[u8],
) -> windows::core::Result<D3d11SharedTexture> {
    create_shared_texture(luid, w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false, Some((rgba, w * 4)))
}

/// A texture of `format` on the adapter `luid` names, shared as an NT
/// handle. `compute`: bound for a compute shader's output as well as for
/// sampling, as the texture a converted eye is written to is. `init`: its
/// first contents and their row pitch.
fn create_shared_texture(
    luid: [u8; 8],
    w: u32,
    h: u32,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    compute: bool,
    init: Option<(&[u8], u32)>,
) -> windows::core::Result<D3d11SharedTexture> {
    // SAFETY: direct D3D11/DXGI COM calls; every fallible call is `?`-checked
    // and out-params are initialised to `None` before use.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
        let target = LUID {
            LowPart: u32::from_le_bytes([luid[0], luid[1], luid[2], luid[3]]),
            HighPart: i32::from_le_bytes([luid[4], luid[5], luid[6], luid[7]]),
        };
        let adapter: IDXGIAdapter = factory.EnumAdapterByLuid(target)?;

        let mut device: Option<ID3D11Device> = None;
        let mut context: Option<ID3D11DeviceContext> = None;
        D3D11CreateDevice(
            &adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            None,
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )?;
        let device = device.unwrap();
        let context = context.unwrap();

        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: if compute {
                (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32
            } else {
                D3D11_BIND_SHADER_RESOURCE.0 as u32
            },
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32,
        };
        let init = init.map(|(bytes, pitch)| D3D11_SUBRESOURCE_DATA {
            pSysMem: bytes.as_ptr() as *const core::ffi::c_void,
            SysMemPitch: pitch,
            SysMemSlicePitch: 0,
        });
        let mut tex: Option<ID3D11Texture2D> = None;
        device.CreateTexture2D(&desc, init.as_ref().map(|i| i as *const _), Some(&mut tex))?;
        let texture = tex.unwrap();
        // Flush so the initial-data upload completes and is visible to the
        // importing (Vulkan) device before it reads the shared texture.
        context.Flush();

        let dxgi_res: IDXGIResource1 = texture.cast()?;
        let handle = dxgi_res.CreateSharedHandle(None, GENERIC_ALL.0, None)?;

        Ok(D3d11SharedTexture {
            device,
            context,
            texture,
            handle,
            width: w,
            height: h,
        })
    }
}

/// Block the calling thread until the GPU has completed the work submitted to
/// `context` so far — used to fence a `CopySubresourceRegion` before its result
/// is read across-API (on the Vulkan device, from another thread). Uses a
/// `D3D11_QUERY_EVENT`: `End` records a marker after the copy, and `GetData`
/// returns `S_OK` once the GPU retires it. Best-effort (returns immediately if
/// the query can't be created).
///
/// # Safety
/// `device`/`context` must be live D3D11 objects on the same device.
unsafe fn d3d11_wait_gpu_idle(device: &ID3D11Device, context: &ID3D11DeviceContext) {
    // Measurement escape hatch (repro only): skip the GPU fence to isolate how
    // much of the worker time is the GPU wait vs CPU-side resource creation.
    if std::env::var_os("VR180_NOFENCE").is_some() {
        return;
    }
    use windows::Win32::Graphics::Direct3D11::{D3D11_QUERY_DESC, D3D11_QUERY_EVENT, ID3D11Query};
    let qdesc = D3D11_QUERY_DESC { Query: D3D11_QUERY_EVENT, MiscFlags: 0 };
    let mut query: Option<ID3D11Query> = None;
    if device.CreateQuery(&qdesc, Some(&mut query)).is_err() {
        return;
    }
    let Some(query) = query else { return };
    context.End(&query);
    // Poll until the event retires (the copy completes in well under a
    // millisecond). `GetData` writes a non-zero BOOL only once the GPU has
    // signaled the event; while pending it returns S_FALSE and leaves the
    // output untouched. (windows-rs maps both S_OK and S_FALSE to `Ok`, so we
    // read completion from the written BOOL, not the HRESULT.) Bounded so a
    // driver hiccup can't hang the worker forever.
    let mut done: i32 = 0;
    for _ in 0..5_000_000u32 {
        let _ = context.GetData(
            &query,
            Some(&mut done as *mut i32 as *mut core::ffi::c_void),
            std::mem::size_of::<i32>() as u32,
            0,
        );
        if done != 0 {
            return;
        }
        // Yield rather than busy-spin: the wait is GPU-bound (multiple ms), so
        // hand the core to the decoder/main threads instead of burning it.
        std::thread::yield_now();
    }
    tracing::warn!("d3d11_wait_gpu_idle: query did not retire within bound");
}

/// Copy one array slice of a D3D11 texture (e.g. a `d3d11va` decoder DPB
/// slice) into a fresh single-slice **shareable** texture of the same format,
/// flush, and export an NT handle — ready to import into Vulkan. This is the
/// per-frame analogue of `create_d3d11_test_texture` but sourcing pixels from
/// an existing GPU texture instead of CPU init data, so the frame never
/// touches system memory.
///
/// # Safety
/// `src`/`device`/`context` must be live D3D11 objects on the same device,
/// and `slice` a valid subresource index of `src`.
pub unsafe fn share_d3d11_texture_slice(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    src: &ID3D11Texture2D,
    slice: u32,
) -> windows::core::Result<D3d11SharedTexture> {
    let mut sdesc = D3D11_TEXTURE2D_DESC::default();
    src.GetDesc(&mut sdesc);
    let (w, h) = (sdesc.Width, sdesc.Height);
    let desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: sdesc.Format, // e.g. DXGI_FORMAT_P010 for 10-bit HEVC
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32,
    };
    let mut tex: Option<ID3D11Texture2D> = None;
    device.CreateTexture2D(&desc, None, Some(&mut tex))?;
    let texture = tex.unwrap();
    // GPU→GPU copy of the decoder's slice into our shareable texture.
    context.CopySubresourceRegion(&texture, 0, 0, 0, 0, src, slice, None);
    context.Flush();
    // ── Cross-API sync ──────────────────────────────────────────────
    // Block until the GPU has actually FINISHED the copy before we hand the
    // shared handle to the (other-thread) Vulkan importer. `Flush` only
    // *submits* the copy; it returns immediately. Without waiting, the
    // importer can sample the texture mid-copy — and because P010's chroma
    // plane is copied after the luma plane, the symptom is correct luma with
    // stale/garbled chroma (the orange/blue cast). A D3D11 EVENT query
    // signals when the GPU reaches this point, i.e. the copy is done and the
    // bytes are live in VRAM; the later Vulkan import/sample then reads
    // completed data with no cross-queue primitive needed. This runs on the
    // decode worker thread (never the wgpu/main thread), so the brief CPU spin
    // is safe — no Lesson-#1 deadlock risk.
    d3d11_wait_gpu_idle(device, context);
    let dxgi_res: IDXGIResource1 = texture.cast()?;
    let handle = dxgi_res.CreateSharedHandle(None, GENERIC_ALL.0, None)?;
    Ok(D3d11SharedTexture {
        device: device.clone(),
        context: context.clone(),
        texture,
        handle,
        width: w,
        height: h,
    })
}

/// HLSL: a 2-plane YCbCr texture (Y plane SRV + UV plane SRV) → RGBA16 UAV,
/// with BT.709 limited-range expansion and a box downscale to the output dims.
/// Done on the D3D11 side because the multi-plane source imports into Vulkan
/// with a broken chroma-plane offset — but a single-plane RGBA16 imports
/// cleanly. SRVs (unlike `CopySubresourceRegion`) DO work on NV12/P010 planes.
///
/// The plane SRV formats and the range-expansion constants both depend on the
/// source's bit depth (NV12 vs P010) — see [`hw_plane_layout`]; the YCbCr→RGB
/// matrix follows the stream's colorspace tag (`gpu::yuv_matrix_constants`:
/// BT.709, or BT.2020 for the QooCam's HLG stream). Range AND matrix ride the
/// cbuffer so ONE compiled shader serves every source; the output is RGBA16
/// either way, so everything downstream is depth-agnostic.
const YCBCR_TO_RGBA16_HLSL: &str = r#"
Texture2D<float>  Ytex  : register(t0);
Texture2D<float2> UVtex : register(t1);
SamplerState      smp   : register(s0);
RWTexture2D<unorm float4> Outp : register(u0);
cbuffer CB : register(b0) {
    uint src_w; uint src_h; uint out_w; uint out_h;
    float y_scale; float y_off; float c_scale; float c_off;
    float r_v; float g_u; float g_v; float b_u;
};
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= out_w || id.y >= out_h) return;
    float sx = (float)src_w / (float)out_w;
    float sy = (float)src_h / (float)out_h;
    int kx = max(1, (int)ceil(sx));
    int ky = max(1, (int)ceil(sy));
    float cx = ((float)id.x + 0.5) * sx;
    float cy = ((float)id.y + 0.5) * sy;
    float3 acc = float3(0, 0, 0);
    [loop] for (int j = 0; j < ky; j++) {
        [loop] for (int i = 0; i < kx; i++) {
            float ox = (((float)i + 0.5) / (float)kx - 0.5) * sx;
            float oy = (((float)j + 0.5) / (float)ky - 0.5) * sy;
            float2 uvc = float2(cx + ox, cy + oy) / float2((float)src_w, (float)src_h);
            float y  = Ytex.SampleLevel(smp, uvc, 0);
            float2 c = UVtex.SampleLevel(smp, uvc, 0);
            float yl = y   * y_scale + y_off;
            float ul = c.x * c_scale + c_off;
            float vl = c.y * c_scale + c_off;
            acc += float3(
                saturate(yl + r_v * vl),
                saturate(yl + g_u * ul + g_v * vl),
                saturate(yl + b_u * ul));
        }
    }
    acc /= (float)(kx * ky);
    Outp[id.xy] = float4(acc, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvDims {
    src_w: u32,
    src_h: u32,
    out_w: u32,
    out_h: u32,
    /// Range expansion `(y_scale, y_off, c_scale, c_off)` for the source bit
    /// depth + range tag — `gpu::yuv_range_constants`.
    y_scale: f32,
    y_off: f32,
    c_scale: f32,
    c_off: f32,
    /// YCbCr→RGB coefficients `(r_v, g_u, g_v, b_u)` — `gpu::yuv_matrix_constants`.
    r_v: f32,
    g_u: f32,
    g_v: f32,
    b_u: f32,
}

/// Plane SRV formats + SOURCE bit depth for a d3d11va decoder output format.
/// `None` = a format this converter cannot sample.
///
/// The DPB format follows the source bit depth: 8-bit H.264/HEVC decodes to
/// **NV12**, 10-bit to **P010**. A plane SRV's format must match the plane's
/// own format, so asking for `R16_UNORM` on NV12 fails `CreateShaderResourceView`
/// outright (`E_INVALIDARG`).
///
/// The range-expansion constants are NOT baked here any more: `convert`
/// asks [`crate::gpu::yuv_range_constants`] for them with this depth and the
/// stream's range tag, so the D3D11 converter and every P010 kernel on the
/// macOS side read the same four numbers from one function. That is what
/// keeps a full-range clip rendering the same on the fast path as on the CPU
/// fallback. (P010 keeps its 10 bits in the HIGH bits of each 16-bit word, so
/// P010 and P016 share constants — both blacks normalize to 4096/65535.)
fn hw_plane_layout(
    fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> Option<(
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    u8,
)> {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_FORMAT_P016, DXGI_FORMAT_R16G16_UNORM,
        DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8_UNORM,
    };
    match fmt {
        DXGI_FORMAT_NV12 => Some((DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM, 8)),
        DXGI_FORMAT_P010 | DXGI_FORMAT_P016 =>
            Some((DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16G16_UNORM, 10)),
        _ => None,
    }
}

/// Can the D3D11 plane converter handle a source with this **AVPixelFormat**
/// (the value in `AVCodecParameters::format`)?
///
/// The zero-copy iterators call this at CONSTRUCTION so an unsupported source
/// declines up front and the caller falls back to the portable path. Failing
/// on the first frame instead would be unrecoverable: every caller treats a
/// successful constructor as "zero-copy is on", so there is no fallback left
/// by then — the same trap the VRAM pre-flight check exists to avoid.
pub fn hw_convert_supports_pix_fmt(av_pix_fmt: i32) -> bool {
    use ffmpeg_next::ffi::*;
    #[allow(non_upper_case_globals)]
    match av_pix_fmt {
        // → NV12 in the DPB.
        x if x == AVPixelFormat::AV_PIX_FMT_YUV420P as i32
            || x == AVPixelFormat::AV_PIX_FMT_YUVJ420P as i32
            || x == AVPixelFormat::AV_PIX_FMT_NV12 as i32 => true,
        // → P010 in the DPB.
        x if x == AVPixelFormat::AV_PIX_FMT_YUV420P10LE as i32
            || x == AVPixelFormat::AV_PIX_FMT_P010LE as i32 => true,
        _ => false,
    }
}

/// A cached D3D11 compute pipeline that converts a 2-plane YCbCr texture
/// (**NV12 or P010** — whichever bit depth the source decodes to) to a
/// single-plane RGBA16 (+ box downscale). One per D3D11 device (the OSV
/// streams decode on separate `d3d11va` devices, so the iterator keeps one
/// converter per stream). Built once; `convert` runs per frame and reads the
/// source's format off the texture, so one converter serves either depth.
pub struct P010Converter {
    cs: windows::Win32::Graphics::Direct3D11::ID3D11ComputeShader,
    sampler: windows::Win32::Graphics::Direct3D11::ID3D11SamplerState,
    cbuffer: windows::Win32::Graphics::Direct3D11::ID3D11Buffer,
}

impl std::fmt::Debug for P010Converter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("P010Converter").finish_non_exhaustive()
    }
}

impl P010Converter {
    /// Compile the converter for a specific D3D11 device.
    pub fn new(device: &ID3D11Device) -> windows::core::Result<Self> {
        use windows::core::s;
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_BIND_CONSTANT_BUFFER, D3D11_BUFFER_DESC, D3D11_FILTER_MIN_MAG_MIP_LINEAR,
            D3D11_SAMPLER_DESC, D3D11_TEXTURE_ADDRESS_CLAMP, D3D11_USAGE_DEFAULT,
            ID3D11ComputeShader, ID3D11SamplerState,
        };
        unsafe {
            let mut blob: Option<ID3DBlob> = None;
            let mut errs: Option<ID3DBlob> = None;
            let hr = D3DCompile(
                YCBCR_TO_RGBA16_HLSL.as_ptr() as *const core::ffi::c_void,
                YCBCR_TO_RGBA16_HLSL.len(),
                None,
                None,
                None,
                s!("main"),
                s!("cs_5_0"),
                0,
                0,
                &mut blob,
                Some(&mut errs),
            );
            if hr.is_err() {
                if let Some(e) = errs {
                    let msg = std::slice::from_raw_parts(
                        e.GetBufferPointer() as *const u8, e.GetBufferSize());
                    tracing::error!("P010Converter HLSL compile: {}", String::from_utf8_lossy(msg));
                }
                hr?;
            }
            let blob = blob.unwrap();
            let bytecode = std::slice::from_raw_parts(
                blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
            let mut cs: Option<ID3D11ComputeShader> = None;
            device.CreateComputeShader(bytecode, None, Some(&mut cs))?;

            let sdesc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                MaxLOD: f32::MAX,
                ..Default::default()
            };
            let mut sampler: Option<ID3D11SamplerState> = None;
            device.CreateSamplerState(&sdesc, Some(&mut sampler))?;

            let bdesc = D3D11_BUFFER_DESC {
                ByteWidth: std::mem::size_of::<ConvDims>() as u32,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                ..Default::default()
            };
            let mut cbuffer = None;
            device.CreateBuffer(&bdesc, None, Some(&mut cbuffer))?;

            Ok(Self { cs: cs.unwrap(), sampler: sampler.unwrap(), cbuffer: cbuffer.unwrap() })
        }
    }

    /// Convert a single-slice NV12 **or** P010 texture (must have
    /// `BIND_SHADER_RESOURCE`) to a fresh shareable RGBA16 texture at
    /// `out_w × out_h`, exported as an NT handle ready to import single-plane
    /// into Vulkan. The plane SRV formats and bit depth come from the source
    /// texture's own format; `full_range` is the stream's `color_range == JPEG`
    /// tag, and together they select the expansion constants via
    /// [`crate::gpu::yuv_range_constants`]; `bt2020` is its `colorspace ==
    /// BT.2020` tag and selects the matrix via [`crate::gpu::yuv_matrix_constants`].
    ///
    /// # Safety
    /// `device`/`context` must own `src_yuv`; `src_yuv` must be a live
    /// shader-resource NV12/P010 texture of `src_w × src_h`.
    pub unsafe fn convert(
        &self,
        device: &ID3D11Device,
        context: &ID3D11DeviceContext,
        src_yuv: &ID3D11Texture2D,
        src_w: u32,
        src_h: u32,
        out_w: u32,
        out_h: u32,
        full_range: bool,
        bt2020: bool,
    ) -> windows::core::Result<D3d11SharedTexture> {
        use windows::Win32::Graphics::Direct3D::D3D11_SRV_DIMENSION_TEXTURE2D;
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS,
            D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC_0,
            D3D11_TEX2D_SRV, D3D11_TEX2D_UAV, D3D11_UAV_DIMENSION_TEXTURE2D,
            D3D11_UNORDERED_ACCESS_VIEW_DESC, D3D11_UNORDERED_ACCESS_VIEW_DESC_0,
            D3D11_USAGE_DEFAULT, ID3D11ShaderResourceView, ID3D11UnorderedAccessView,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R16G16B16A16_UNORM, DXGI_SAMPLE_DESC,
        };

        // Plane formats + range constants follow the SOURCE's bit depth (NV12
        // vs P010); an unsupported format is refused here rather than handed to
        // CreateShaderResourceView, which would fail with a bare E_INVALIDARG.
        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
        src_yuv.GetDesc(&mut src_desc);
        let (y_fmt, uv_fmt, bits) = hw_plane_layout(src_desc.Format).ok_or_else(|| {
            windows::core::Error::new(
                windows::Win32::Foundation::E_INVALIDARG,
                format!("unsupported d3d11va plane format {:?}", src_desc.Format),
            )
        })?;

        // ONE source of truth for the expansion constants, shared with the
        // macOS P010 kernels: depth from the texture, range from the stream tag.
        let range = crate::gpu::yuv_range_constants(bits, full_range);
        let mat = crate::gpu::yuv_matrix_constants(bt2020);

        // Output RGBA16 texture: UAV (compute writes) + SRV (Vulkan import
        // samples) + shareable NT handle.
        let odesc = D3D11_TEXTURE2D_DESC {
            Width: out_w,
            Height: out_h,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R16G16B16A16_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_UNORDERED_ACCESS.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED.0) as u32,
        };
        let mut out_tex: Option<ID3D11Texture2D> = None;
        device.CreateTexture2D(&odesc, None, Some(&mut out_tex))?;
        let out_tex = out_tex.unwrap();

        // Plane SRVs on the source (format selects the plane).
        let mk_srv = |fmt| -> windows::core::Result<ID3D11ShaderResourceView> {
            let d = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: fmt,
                ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1 },
                },
            };
            let mut v = None;
            device.CreateShaderResourceView(src_yuv, Some(&d), Some(&mut v))?;
            Ok(v.unwrap())
        };
        let srv_y = mk_srv(y_fmt)?;
        let srv_uv = mk_srv(uv_fmt)?;

        let uav_desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_UNORM,
            ViewDimension: D3D11_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D11_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D11_TEX2D_UAV { MipSlice: 0 },
            },
        };
        let mut uav: Option<ID3D11UnorderedAccessView> = None;
        device.CreateUnorderedAccessView(&out_tex, Some(&uav_desc), Some(&mut uav))?;
        let _ = D3D11_USAGE_DEFAULT;

        let dims = ConvDims {
            src_w, src_h, out_w, out_h,
            y_scale: range[0], y_off: range[1], c_scale: range[2], c_off: range[3],
            r_v: mat[0], g_u: mat[1], g_v: mat[2], b_u: mat[3],
        };
        context.UpdateSubresource(
            &self.cbuffer, 0, None,
            &dims as *const ConvDims as *const core::ffi::c_void, 0, 0,
        );

        context.CSSetShader(&self.cs, None);
        context.CSSetSamplers(0, Some(&[Some(self.sampler.clone())]));
        context.CSSetConstantBuffers(0, Some(&[Some(self.cbuffer.clone())]));
        context.CSSetShaderResources(0, Some(&[Some(srv_y.clone()), Some(srv_uv.clone())]));
        context.CSSetUnorderedAccessViews(0, 1, Some(&Some(uav.clone().unwrap())), None);
        context.Dispatch((out_w + 7) / 8, (out_h + 7) / 8, 1);
        // Unbind the UAV so the texture can be read/shared.
        context.CSSetUnorderedAccessViews(0, 1, Some(&None), None);
        context.Flush();
        // NOTE: no GPU fence here — the caller converts BOTH eyes (on their two
        // separate d3d11va devices) and then fences both via
        // `D3d11SharedTexture::wait_gpu_idle`, so the two streams' decode+convert
        // overlap on the GPU instead of serializing.
        let dxgi_res: IDXGIResource1 = out_tex.cast()?;
        let handle = dxgi_res.CreateSharedHandle(None, GENERIC_ALL.0, None)?;
        Ok(D3d11SharedTexture {
            device: device.clone(),
            context: context.clone(),
            texture: out_tex,
            handle,
            width: out_w,
            height: out_h,
        })
    }
}

impl VulkanImportCtx {
    /// Import a shared **RGBA16** eye (the D3D11-converted single-plane output
    /// of [`P010Converter::convert`]) into wgpu as `Rgba16Unorm`. Single-plane,
    /// so it imports cleanly (unlike the multi-plane P010).
    ///
    /// # Safety
    /// `eye.handle` must be a live shared NT handle for an `R16G16B16A16_UNORM`
    /// texture of `eye.width`×`eye.height` on the same device as `self`.
    pub unsafe fn import_rgba16(
        &self,
        wgpu_device: &wgpu::Device,
        eye: &D3d11SharedTexture,
    ) -> crate::Result<wgpu::Texture> {
        import_d3d11_handle_to_wgpu(
            wgpu_device,
            self,
            eye.handle,
            eye.width,
            eye.height,
            wgpu::TextureFormat::Rgba16Unorm,
            vk::Format::R16G16B16A16_UNORM,
        )
    }
}

/// A shareable D3D11 texture that ANOTHER process owns (the `braw_helper`
/// zero-copy pool), imported into wgpu as an RGBA8 texture aliasing its
/// memory. Holds the NT handle this process duplicated out of the owner
/// (closed on drop; Vulkan dup'd its own reference at import time, so the
/// texture outlives the handle) — the Windows twin of the macOS
/// `IOSurfacePlaneTexture`.
pub struct ImportedSharedTexture {
    pub texture: wgpu::Texture,
    pub width: u32,
    pub height: u32,
    handle: HANDLE,
}

impl std::fmt::Debug for ImportedSharedTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImportedSharedTexture").field("handle", &self.handle.0)
            .field("width", &self.width).field("height", &self.height).finish()
    }
}

// SAFETY: the only non-Send/Sync member is the NT handle, an opaque kernel
// object reference that any thread may close exactly once (Drop does); the
// wgpu texture is Send + Sync on its own. Same reasoning as the COM-holding
// `D3d11SharedTexture`.
unsafe impl Send for ImportedSharedTexture {}
unsafe impl Sync for ImportedSharedTexture {}

impl Drop for ImportedSharedTexture {
    fn drop(&mut self) {
        if !self.handle.is_invalid() && !self.handle.0.is_null() {
            // SAFETY: a handle this process owns (DuplicateHandle gave us our
            // own reference), closed exactly once.
            unsafe { let _ = CloseHandle(self.handle); }
        }
    }
}

impl VulkanImportCtx {
    /// Import an **RGBA8** shareable texture created by process `owner_pid`
    /// (`handle_value` is the NT handle AS SEEN IN THAT PROCESS): duplicate
    /// the handle into this process, then alias the texture's memory as a
    /// `Rgba8Unorm` wgpu texture. The owner must have created it on the
    /// adapter of this context's Vulkan device (`vulkan_device_luid`).
    ///
    /// # Safety
    /// `handle_value` must name a live shared NT handle for an
    /// `R8G8B8A8_UNORM` texture of `w`×`h` in `owner_pid`.
    pub unsafe fn import_foreign_rgba8(
        &self,
        wgpu_device: &wgpu::Device,
        owner_pid: u32,
        handle_value: u64,
        w: u32,
        h: u32,
    ) -> crate::Result<ImportedSharedTexture> {
        use windows::Win32::Foundation::{DuplicateHandle, DUPLICATE_SAME_ACCESS};
        use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcess, PROCESS_DUP_HANDLE};
        let owner = OpenProcess(PROCESS_DUP_HANDLE, false, owner_pid)
            .map_err(|e| crate::Error::Ffmpeg(format!("OpenProcess({owner_pid}) for the zero-copy pool: {e}")))?;
        let mut local = HANDLE::default();
        let dup = DuplicateHandle(
            owner, HANDLE(handle_value as usize as *mut core::ffi::c_void), GetCurrentProcess(),
            &mut local, 0, false, DUPLICATE_SAME_ACCESS,
        );
        let _ = CloseHandle(owner);
        dup.map_err(|e| crate::Error::Ffmpeg(format!(
            "DuplicateHandle({handle_value:#x} from pid {owner_pid}) for the zero-copy pool: {e}")))?;
        let texture = match import_d3d11_handle_to_wgpu(
            wgpu_device, self, local, w, h,
            wgpu::TextureFormat::Rgba8Unorm, vk::Format::R8G8B8A8_UNORM,
        ) {
            Ok(texture) => texture,
            Err(e) => {
                let _ = CloseHandle(local);
                return Err(crate::Error::Ffmpeg(format!(
                    "the zero-copy pool's texture cannot be imported on this GPU ({e}) — is the helper on the same adapter?")));
            }
        };
        Ok(ImportedSharedTexture { texture, width: w, height: h, handle: local })
    }
}

/// Minimal mirror of libavutil's `AVD3D11VADeviceContext` (ffmpeg-sys-next
/// doesn't generate a binding for it). Field order/layout matches
/// `libavutil/hwcontext_d3d11va.h`; we only read `device`/`device_context`.
#[repr(C)]
struct D3D11VADeviceContextLayout {
    device: *mut core::ffi::c_void,         // ID3D11Device*
    device_context: *mut core::ffi::c_void, // ID3D11DeviceContext*
    video_device: *mut core::ffi::c_void,
    video_context: *mut core::ffi::c_void,
    lock: *mut core::ffi::c_void,
    unlock: *mut core::ffi::c_void,
    lock_ctx: *mut core::ffi::c_void,
}

/// Pull the decoder-output D3D11 texture (and its array-slice index) plus the
/// ffmpeg-owned D3D11 device/context out of a `d3d11va`-decoded frame
/// (`AV_PIX_FMT_D3D11`). The decoded texture is one slice of the decoder's DPB
/// **array**; callers `CopySubresourceRegion` `array_index` into a shareable
/// texture created on the returned `device`.
///
/// Returned COM interfaces are AddRef'd clones (independently valid). Returns
/// `None` if the frame isn't a d3d11va GPU frame.
///
/// # Safety
/// `frame` must be a live `AV_PIX_FMT_D3D11` frame from a d3d11va decoder.
pub unsafe fn extract_d3d11_from_frame(
    frame: &ffmpeg_next::frame::Video,
) -> Option<(ID3D11Texture2D, u32, ID3D11Device, ID3D11DeviceContext)> {
    use ffmpeg_next::ffi::{AVHWDeviceContext, AVHWFramesContext};
    let av = frame.as_ptr();
    if av.is_null() {
        return None;
    }
    let tex_raw = (*av).data[0] as *mut core::ffi::c_void;
    if tex_raw.is_null() {
        return None;
    }
    let array_index = (*av).data[1] as usize as u32;

    let frames_ref = (*av).hw_frames_ctx;
    if frames_ref.is_null() {
        return None;
    }
    let fctx = (*frames_ref).data as *const AVHWFramesContext;
    let dev_ref = (*fctx).device_ref;
    if dev_ref.is_null() {
        return None;
    }
    let dctx = (*dev_ref).data as *const AVHWDeviceContext;
    let d3d11ctx = (*dctx).hwctx as *const D3D11VADeviceContextLayout;
    if d3d11ctx.is_null() {
        return None;
    }
    let device_raw = (*d3d11ctx).device as *mut core::ffi::c_void;
    let context_raw = (*d3d11ctx).device_context as *mut core::ffi::c_void;

    let tex = ID3D11Texture2D::from_raw_borrowed(&tex_raw)?.clone();
    let device = ID3D11Device::from_raw_borrowed(&device_raw)?.clone();
    let context = ID3D11DeviceContext::from_raw_borrowed(&context_raw)?.clone();
    Some((tex, array_index, device, context))
}

/// Copy one array slice of a `d3d11va` DPB texture into a fresh single-slice
/// **shader-resource** texture of the SAME format (no share). The decoder's DPB
/// array has only `BIND_DECODER`, so it can't be SRV-sampled directly; this
/// gives us an SRV-able copy for [`P010Converter::convert`]. Format-agnostic:
/// NV12 in, NV12 out; P010 in, P010 out.
///
/// # Safety
/// `device`/`context` own `src`; `slice` is a valid subresource of `src`.
unsafe fn copy_slice_to_shader_texture(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    src: &ID3D11Texture2D,
    slice: u32,
    w: u32,
    h: u32,
) -> Option<ID3D11Texture2D> {
    let mut sdesc = D3D11_TEXTURE2D_DESC::default();
    src.GetDesc(&mut sdesc);
    let desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: sdesc.Format, // NV12 (8-bit source) or P010 (10-bit)
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let mut tex: Option<ID3D11Texture2D> = None;
    device.CreateTexture2D(&desc, None, Some(&mut tex)).ok()?;
    let tex = tex.unwrap();
    // Copy ONLY the requested w×h top-left region, not the whole source
    // subresource. The d3d11va DPB texture is frequently allocated wider than
    // the coded frame (NVDEC aligns the width — e.g. 5952 → 6016), and those
    // extra columns are black padding. An explicit box copies just the valid
    // pixels into the (w×h) shader texture so the converter never samples the
    // padding. (Both formats are 4:2:0, so w/h must be even — coded dims are.)
    let src_box = windows::Win32::Graphics::Direct3D11::D3D11_BOX {
        left: 0, top: 0, front: 0, right: w, bottom: h, back: 1,
    };
    context.CopySubresourceRegion(&tex, 0, 0, 0, 0, src, slice, Some(&src_box));
    // No flush here — `convert` flushes + GPU-fences after its compute pass,
    // which is ordered after this copy on the same context.
    Some(tex)
}

/// Decode-frame → shareable **RGBA16** eye, doing the YCbCr→RGB on the D3D11
/// side (the multi-plane source imports into Vulkan with a broken chroma-plane
/// offset; a single-plane RGBA16 imports cleanly). Lazily builds the converter
/// for the frame's device. `work_w`/`work_h` is the (downscaled) preview
/// working resolution. After this returns the source frame can be dropped.
///
/// Takes either bit depth — NV12 (8-bit source) or P010 (10-bit) — and always
/// produces RGBA16, so callers are depth-agnostic. `full_range` is the STREAM's
/// `color_range == JPEG` tag (read once at iterator construction, the same
/// field the CPU `SbsFisheyeIter` honours); with it the fast path and the CPU
/// fallback expand a full-range clip identically. Iterators that can be handed
/// an arbitrary file should still gate on [`hw_convert_supports_pix_fmt`] at
/// construction: reaching a refusal HERE is mid-stream, where no fallback is
/// left. `bt2020` is the stream's `colorspace == BT.2020` tag (the QooCam's
/// HLG stream); every other camera file is BT.709 — the CPU path makes the
/// same choice through swscale (`swscale::set_yuv_source`).
///
/// # Safety
/// `frame` must be a live `AV_PIX_FMT_D3D11` frame from a d3d11va decoder.
pub unsafe fn share_eye_converted(
    frame: &ffmpeg_next::frame::Video,
    converter: &mut Option<P010Converter>,
    work_w: u32,
    work_h: u32,
    full_range: bool,
    bt2020: bool,
) -> Option<D3d11SharedTexture> {
    let (tex, slice, dev, dctx) = extract_d3d11_from_frame(frame)?;
    if converter.is_none() {
        match P010Converter::new(&dev) {
            Ok(c) => *converter = Some(c),
            Err(e) => {
                tracing::error!("P010Converter::new failed: {e}");
                return None;
            }
        }
    }
    let conv = converter.as_ref().unwrap();
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    tex.GetDesc(&mut desc);
    // Use the frame's CODED dims as the valid content size, NOT the D3D11
    // texture's allocated dims — d3d11va/NVDEC often pads the DPB texture wider
    // than the coded frame (e.g. 5952 → 6016) with black padding columns. The
    // copy + convert work on the coded region only, so the box-downscale can't
    // fold that padding into the right edge (which showed as a black vertical
    // bar on the EAC Lens-B s0 right face; latent on the OSV fisheye corner).
    let (nw, nh) = (
        frame.width().min(desc.Width).max(2) & !1,
        frame.height().min(desc.Height).max(2) & !1,
    );
    let planar = copy_slice_to_shader_texture(&dev, &dctx, &tex, slice, nw, nh)?;
    match conv.convert(&dev, &dctx, &planar, nw, nh, work_w, work_h, full_range, bt2020) {
        Ok(shared) => Some(shared),
        Err(e) => {
            tracing::warn!("share_eye_converted: convert failed: {e}");
            None
        }
    }
}

/// One-call extract + share for a `d3d11va`-decoded frame: pull the decoder's
/// DPB texture/slice/device, `CopySubresourceRegion` the slice into a fresh
/// shareable single-slice texture, and export it as an NT handle. After this
/// returns, the source `frame` can be dropped/recycled by ffmpeg immediately —
/// the pixels live in our own copy. Keeps all `windows`/COM types inside this
/// crate so the GUI worker can stay dependency-free.
///
/// Returns `None` if the frame isn't a d3d11va GPU frame or the share fails.
///
/// # Safety
/// `frame` must be a live `AV_PIX_FMT_D3D11` frame from a d3d11va decoder.
pub unsafe fn share_eye_from_frame(
    frame: &ffmpeg_next::frame::Video,
) -> Option<D3d11SharedTexture> {
    let (tex, slice, dev, dctx) = extract_d3d11_from_frame(frame)?;
    match share_d3d11_texture_slice(&dev, &dctx, &tex, slice) {
        Ok(shared) => Some(shared),
        Err(e) => {
            tracing::warn!("share_eye_from_frame: share slice failed: {e}");
            None
        }
    }
}

/// Import a shared D3D11 NT handle into wgpu's Vulkan device as a wgpu
/// `Texture` that **aliases the D3D11 texture's GPU memory** (zero-copy).
/// `wgpu_format` / `vk_format` must be a matching pair (e.g. `Rgba8Unorm` /
/// `R8G8B8A8_UNORM`). The wgpu texture does not own the memory (`External`);
/// wgpu won't free it.
///
/// A driver that refuses any step (a handle from another adapter, a format
/// it does not share, no memory left) is an `Err`, with what was made up
/// to there destroyed: the caller's frame fails, the process does not.
///
/// # Safety
/// `handle` must be a valid shared NT handle for a texture of `w`×`h` in
/// `vk_format` on the same physical device as `ctx`.
pub unsafe fn import_d3d11_handle_to_wgpu(
    wgpu_device: &wgpu::Device,
    ctx: &VulkanImportCtx,
    handle: HANDLE,
    w: u32,
    h: u32,
    wgpu_format: wgpu::TextureFormat,
    vk_format: vk::Format,
) -> crate::Result<wgpu::Texture> {
    let refused = |what: &str, e: &dyn std::fmt::Display| crate::Error::Wgpu(format!("importing a D3D11 texture into Vulkan: {what}: {e}"));
    let Some(hal_device) = wgpu_device.as_hal::<Vulkan>() else {
        return Err(crate::Error::Wgpu("importing a D3D11 texture into Vulkan: the renderer is not on Vulkan".into()));
    };
    let handle_type = vk::ExternalMemoryHandleTypeFlags::D3D11_TEXTURE;

    // 1. Create a VkImage flagged for external memory.
    let mut ext = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle_type);
    let img_ci = vk::ImageCreateInfo::default()
        .push_next(&mut ext)
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk_format)
        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = ctx.device.create_image(&img_ci, None).map_err(|e| refused("vkCreateImage", &e))?;
    // From here on a refusal has an image to destroy.
    let give_up = |what: &str, e: &dyn std::fmt::Display| {
        ctx.device.destroy_image(image, None);
        refused(what, e)
    };

    // 2. Pick a memory type satisfying both the image and the imported handle.
    let mem_req = ctx.device.get_image_memory_requirements(image);
    let mut hprops = vk::MemoryWin32HandlePropertiesKHR::default();
    if let Err(e) = ctx.ext_mem_win32.get_memory_win32_handle_properties(handle_type, handle.0 as _, &mut hprops) {
        return Err(give_up("the driver does not take the handle", &e));
    }
    let mem_props = ctx
        .instance
        .get_physical_device_memory_properties(ctx.physical_device);
    let bits = mem_req.memory_type_bits & hprops.memory_type_bits;
    let Some(mem_type_index) = (0..mem_props.memory_type_count).find(|&i| (bits & (1 << i)) != 0) else {
        return Err(give_up("no memory type", &"none serves both the image and the handle"));
    };

    // 3. Import the handle as dedicated device memory and bind it.
    let mut import = vk::ImportMemoryWin32HandleInfoKHR::default()
        .handle_type(handle_type)
        .handle(handle.0 as _);
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
    let alloc = vk::MemoryAllocateInfo::default()
        .push_next(&mut import)
        .push_next(&mut dedicated)
        .allocation_size(mem_req.size)
        .memory_type_index(mem_type_index);
    let memory = match ctx.device.allocate_memory(&alloc, None) {
        Ok(memory) => memory,
        Err(e) => return Err(give_up("vkAllocateMemory", &e)),
    };
    if let Err(e) = ctx.device.bind_image_memory(image, memory, 0) {
        ctx.device.free_memory(memory, None);
        return Err(give_up("vkBindImageMemory", &e));
    }

    // 4. Wrap the VkImage as a wgpu texture (external — wgpu won't free it).
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
    let hal_desc = wgpu::hal::TextureDescriptor {
        label: Some("d3d11-imported"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu_format,
        usage: wgpu::TextureUses::RESOURCE | wgpu::TextureUses::COPY_SRC,
        memory_flags: wgpu::hal::MemoryFlags::empty(),
        view_formats: vec![],
    };
    let hal_tex = {
        // `Dedicated(memory)` (not `External`): hand the imported VkDeviceMemory
        // to wgpu so it frees BOTH the VkImage and the VkDeviceMemory when the
        // texture drops (`destroy_texture` → `free_memory` + `destroy_image`).
        // `External` would leak a whole frame's memory + image every call — fatal
        // for live playback at 30-50 fps. The NT handle is owned separately and
        // closed in `D3d11SharedTexture::drop`; Vulkan dup'd its own reference at
        // import time, so the imported memory stays valid after the handle closes.
        hal_device.texture_from_raw(
            image,
            &hal_desc,
            None,
            wgpu::hal::vulkan::TextureMemory::Dedicated(memory),
        )
    };
    Ok(wgpu_device.create_texture_from_hal::<Vulkan>(
        hal_tex,
        &wgpu::TextureDescriptor {
            label: Some("d3d11-imported"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        },
    ))
}

impl VulkanImportCtx {
    /// Import a shared **P010** eye (the d3d11va NVDEC output) into wgpu as a
    /// zero-copy `wgpu::TextureFormat::P010` texture aliasing the D3D11 memory.
    /// The returned texture's two planes (`Plane0` = Y/R16, `Plane1` = CbCr/Rg16)
    /// can feed the projection as `EyePicture::Planes`, through plane-aspect views.
    ///
    /// Keep `eye` alive until the projection GPU work that reads this texture has
    /// completed (the D3D11 texture backs the imported memory). The convenience
    /// here is purely so callers (the GUI worker) don't have to name `ash`/`vk`
    /// or `windows` types.
    ///
    /// # Safety
    /// `eye.handle` must be a live shared NT handle for a P010 texture of
    /// `eye.width`×`eye.height` on the same physical device as `self`.
    pub unsafe fn import_p010(
        &self,
        wgpu_device: &wgpu::Device,
        eye: &D3d11SharedTexture,
    ) -> crate::Result<wgpu::Texture> {
        import_d3d11_handle_to_wgpu(
            wgpu_device,
            self,
            eye.handle,
            eye.width,
            eye.height,
            wgpu::TextureFormat::P010,
            vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16,
        )
    }
}

// ── What the GPU's video decoder takes ─────────────────────────────────
//
// A GPU's video decoder has a largest frame, and it differs by maker and
// generation: a card that decodes a camera's 3840 x 3840 streams may not
// take another mode's 4912 x 4912. FFmpeg asks the decoder when the first
// frame arrives, and on a "no" goes on decoding in software INSIDE the
// hardware context, without a word. The portable readers cope with that; the
// zero-copy readers were promised GPU frames and have no path left (a frozen
// preview, an export that fails at its first frame). So the same questions
// are asked here, before a hardware decoder is attached: a "no" up front is
// a clean software decode.

/// The D3D11 decoder profile and surface format FFmpeg asks a device's video
/// decoder for, for a stream of `codec` in `pix_fmt`, and what to call it.
/// `None`: a stream this does not know how FFmpeg asks about; FFmpeg decides.
fn decoder_profile(
    codec: ffmpeg_next::ffi::AVCodecID,
    pix_fmt: ffmpeg_next::ffi::AVPixelFormat,
) -> Option<(windows::core::GUID, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, &'static str)> {
    use ffmpeg_next::ffi::AVCodecID::*;
    use ffmpeg_next::ffi::AVPixelFormat::*;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_DECODER_PROFILE_H264_VLD_NOFGT, D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_FORMAT_P010};
    match (codec, pix_fmt) {
        (AV_CODEC_ID_HEVC, AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUVJ420P) => Some((D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, DXGI_FORMAT_NV12, "HEVC")),
        (AV_CODEC_ID_HEVC, AV_PIX_FMT_YUV420P10LE) => Some((D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10, DXGI_FORMAT_P010, "10-bit HEVC")),
        (AV_CODEC_ID_H264, AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUVJ420P) => Some((D3D11_DECODER_PROFILE_H264_VLD_NOFGT, DXGI_FORMAT_NV12, "H.264")),
        _ => None,
    }
}

/// Whether `device`'s video decoder takes frames of `w` x `h` in `profile`
/// written as `format`: the profile is among the device's, the format is
/// one its decoder writes, and a decoder of that frame size can be made
/// (it is released at once). `Err` says which of them was refused.
///
/// # Safety
/// `device` must be a live D3D11 device.
pub(crate) unsafe fn decoder_takes(
    device: &ID3D11Device,
    profile: windows::core::GUID,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    w: u32,
    h: u32,
) -> std::result::Result<(), String> {
    use windows::Win32::Graphics::Direct3D11::{ID3D11VideoDevice, D3D11_VIDEO_DECODER_CONFIG, D3D11_VIDEO_DECODER_DESC};
    let video: ID3D11VideoDevice = device.cast().map_err(|e| format!("the GPU has no video decoder ({e})"))?;
    let profiles = video.GetVideoDecoderProfileCount();
    if !(0..profiles).any(|i| video.GetVideoDecoderProfile(i).is_ok_and(|g| g == profile)) {
        return Err("its video decoder does not decode this codec".into());
    }
    if !video.CheckVideoDecoderFormat(&profile, format).is_ok_and(|ok| ok.as_bool()) {
        return Err("its video decoder does not write this codec's frames".into());
    }
    let desc = D3D11_VIDEO_DECODER_DESC { Guid: profile, SampleWidth: w, SampleHeight: h, OutputFormat: format };
    let configs = video.GetVideoDecoderConfigCount(&desc).unwrap_or(0);
    for i in 0..configs {
        let mut config = D3D11_VIDEO_DECODER_CONFIG::default();
        if video.GetVideoDecoderConfig(&desc, i, &mut config).is_ok() && video.CreateVideoDecoder(&desc, &config).is_ok() {
            return Ok(());
        }
    }
    Err(format!("its video decoder does not take frames of {w} x {h}"))
}

/// [`decoder_takes`] for the stream `avctx` is about to decode on the D3D11
/// device of `hw_device` (an FFmpeg `AV_HWDEVICE_TYPE_D3D11VA` device). A
/// "no" is logged and kept as the reason hardware decode was declined (the
/// export bar shows it). `VR180_FORCE_HW_DECODE` skips the question, as it
/// skips the memory one.
///
/// # Safety
/// `hw_device` must be a live D3D11VA device reference and `avctx` a codec
/// context filled from its stream's parameters.
pub(crate) unsafe fn decoder_takes_stream(
    hw_device: *mut ffmpeg_next::ffi::AVBufferRef,
    avctx: *const ffmpeg_next::ffi::AVCodecContext,
) -> std::result::Result<(), String> {
    use ffmpeg_next::ffi::AVHWDeviceContext;
    if std::env::var_os("VR180_FORCE_HW_DECODE").is_some() || hw_device.is_null() || avctx.is_null() {
        return Ok(());
    }
    let (w, h) = ((*avctx).width.max(0) as u32, (*avctx).height.max(0) as u32);
    let Some((profile, format, name)) = decoder_profile((*avctx).codec_id, (*avctx).pix_fmt) else { return Ok(()) };
    if w == 0 || h == 0 {
        return Ok(());
    }
    let ctx = (*hw_device).data as *const AVHWDeviceContext;
    if ctx.is_null() || (*ctx).hwctx.is_null() {
        return Ok(());
    }
    // (FFmpeg's `AVD3D11VADeviceContext` starts with the `ID3D11Device*`.)
    let raw = *((*ctx).hwctx as *const *mut core::ffi::c_void);
    let Some(device) = ID3D11Device::from_raw_borrowed(&raw) else { return Ok(()) };
    // `VR180_HW_DECODE_MAX_SIDE=<pixels>`: a diagnostic, to take on a GPU
    // whose decoder takes large frames the paths of one whose decoder stops
    // at that side.
    let pretend = std::env::var("VR180_HW_DECODE_MAX_SIDE").ok().and_then(|v| v.parse::<u32>().ok());
    let answer = match pretend {
        Some(side) if w.max(h) > side => Err(format!("its video decoder does not take frames of {w} x {h}")),
        _ => decoder_takes(device, profile, format, w, h),
    };
    answer.map_err(|why| {
        let said = format!("this GPU's video decoder does not take {name} at {w} × {h}");
        tracing::warn!("hw decode: {said} ({why}): software decode");
        set_decline(Some(said.clone()));
        said
    })
}

// ── VRAM budget for the hardware-decode fast paths ─────────────────────
//
// A d3d11va decoder is expensive out of all proportion to the video: FFmpeg
// asks for a 20-surface DPB (1 work + 16 HEVC refs + 3), and the NVIDIA
// driver commits ~4x the pixel payload per `BIND_DECODER` array slice.
// Measured across seven sources (4K/8K SBS, OSV, .360) within 4%:
//
//     ~240 MiB of VRAM per megapixel of decoded video, per decoder
//
// so an 8192x4096 SBS clip costs ~7.9 GB and a dual-stream OSV ~7.0 GB
// (two 3840x3840 decoders). On a 24 GB card that is invisible; on an 8 GB
// card the pool cannot be allocated at all, and because the pool commits
// LAZILY — `avcodec_open2` succeeds and the failure only appears on the
// first frame — an un-gated zero-copy path does not fail cleanly. It ends
// up decoding to a software pixel format the zero-copy importer cannot
// use, which surfaces as a frozen preview or a truncated export.
//
// Hence: ask DXGI what we can actually commit BEFORE engaging, and let the
// caller take the software path when it will not fit.

/// MiB of device-local video memory this process can still commit, per DXGI
/// (`Budget - CurrentUsage`, clamped at 0). `None` if DXGI is unavailable.
///
/// The budget is advisory and shared with every other app on the GPU, so
/// treat it as a guard rail rather than an exact figure.
pub fn vram_headroom_mib() -> Option<u64> {
    // Test/override hook: pretend the card has this much headroom. Lets a
    // big-GPU dev box exercise the small-GPU path (`VR180_VRAM_BUDGET_MIB=6000`
    // behaves like an 8 GB card with a desktop on it).
    if let Some(v) = std::env::var("VR180_VRAM_BUDGET_MIB").ok()
        .and_then(|s| s.parse::<u64>().ok())
    {
        return Some(v);
    }
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    };
    unsafe {
        let factory = CreateDXGIFactory1::<IDXGIFactory1>().ok()?;
        let adapter = factory.EnumAdapters(0).ok()?;
        let adapter3 = adapter.cast::<IDXGIAdapter3>().ok()?;
        let mut info = Default::default();
        adapter3
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            .ok()?;
        Some(info.Budget.saturating_sub(info.CurrentUsage) / (1024 * 1024))
    }
}

/// MiB a d3d11va decode pool will commit for `streams` (one entry per video
/// stream — dual-stream sources open TWO decoders). See the module note:
/// ~240 MiB per megapixel, per stream.
pub fn decoder_vram_estimate_mib(streams: &[(u32, u32)]) -> u64 {
    const MIB_PER_MEGAPIXEL: f64 = 240.0;
    let megapixels: f64 = streams
        .iter()
        .map(|&(w, h)| (w as f64 * h as f64) / 1.0e6)
        .sum();
    (megapixels * MIB_PER_MEGAPIXEL).ceil() as u64
}

/// Whether a hardware decode of `streams` fits in the current headroom, with
/// room left for the rest of the app (wgpu preview textures, the compositor,
/// whatever else the user is running).
///
/// `VR180_FORCE_HW_DECODE=1` bypasses the check (for testing, or for a user
/// who knows their card is fine and dislikes our margin);
/// `VR180_NO_HW_DECODE=1` forces software everywhere.
pub fn hw_decode_fits(streams: &[(u32, u32)]) -> bool {
    hw_decode_fits_inner(streams)
}

/// Why the last `hw_decode_fits` call declined, for the UI. `None` when the
/// last decision was "fits" (or nothing has asked yet).
pub fn hw_decode_decline_reason() -> Option<String> {
    DECLINE_REASON.lock().unwrap().clone()
}

static DECLINE_REASON: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

fn set_decline(reason: Option<String>) {
    *DECLINE_REASON.lock().unwrap() = reason;
}

fn hw_decode_fits_inner(streams: &[(u32, u32)]) -> bool {
    if std::env::var_os("VR180_NO_HW_DECODE").is_some() {
        tracing::info!("hw decode: disabled by VR180_NO_HW_DECODE");
        set_decline(Some("hardware decode disabled (VR180_NO_HW_DECODE)".into()));
        return false;
    }
    if std::env::var_os("VR180_FORCE_HW_DECODE").is_some() {
        set_decline(None);
        return true;
    }
    // Keep back enough for the preview/compose textures and the desktop; the
    // DXGI budget is shared and a decoder that *just* fits would push the
    // rest of the app into eviction.
    const RESERVE_MIB: u64 = 1024;
    let need = decoder_vram_estimate_mib(streams);
    match vram_headroom_mib() {
        Some(head) => {
            let fits = head >= need + RESERVE_MIB;
            set_decline((!fits).then(|| format!(
                "not enough GPU memory for hardware decode ({:.1} GB needed, {:.1} GB free)",
                need as f64 / 1024.0, head as f64 / 1024.0)));
            if !fits {
                tracing::warn!(
                    "hw decode: {} MiB needed for {} stream(s) + {} MiB reserve, \
                     but only {} MiB of VRAM headroom — using software decode",
                    need, streams.len(), RESERVE_MIB, head,
                );
            } else {
                tracing::info!(
                    "hw decode: {} MiB needed, {} MiB headroom — OK", need, head);
            }
            fits
        }
        // No DXGI answer: assume it fits (the pre-2.6 behaviour) rather than
        // demoting every export on a machine we cannot measure.
        None => {
            tracing::warn!("hw decode: DXGI budget unavailable — assuming it fits");
            set_decline(None);
            true
        }
    }
}

#[cfg(test)]
mod decoder_question_tests {
    use super::*;

    /// Every hardware adapter of this machine with a D3D11 device on it.
    fn devices() -> Vec<(String, ID3D11Device)> {
        let mut out = Vec::new();
        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else { return out };
            let mut index = 0;
            while let Ok(adapter) = factory.EnumAdapters(index) {
                index += 1;
                let Ok(desc) = adapter.GetDesc() else { continue };
                let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..end]);
                let mut device: Option<ID3D11Device> = None;
                let made = D3D11CreateDevice(
                    &adapter, D3D_DRIVER_TYPE_UNKNOWN, HMODULE::default(), D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None, D3D11_SDK_VERSION, Some(&mut device), None, None,
                );
                if let (Ok(()), Some(device)) = (made, device) {
                    out.push((name, device));
                }
            }
        }
        out
    }

    /// The question FFmpeg asks at the first frame, asked of this machine's
    /// own GPUs: a decoder that takes a camera's 10-bit HEVC at a common
    /// size refuses a frame no decoder takes, and says the size.
    #[test]
    fn a_gpu_decoder_takes_a_frame_it_decodes_and_refuses_one_it_cannot() {
        use ffmpeg_next::ffi::{AVCodecID, AVPixelFormat};
        let (profile, format, name) = decoder_profile(AVCodecID::AV_CODEC_ID_HEVC, AVPixelFormat::AV_PIX_FMT_YUV420P10LE).unwrap();
        assert_eq!(name, "10-bit HEVC");
        // What the question is not asked about is left to FFmpeg.
        assert!(decoder_profile(AVCodecID::AV_CODEC_ID_HEVC, AVPixelFormat::AV_PIX_FMT_YUV422P10LE).is_none());
        assert!(decoder_profile(AVCodecID::AV_CODEC_ID_AV1, AVPixelFormat::AV_PIX_FMT_YUV420P).is_none());
        assert!(decoder_profile(AVCodecID::AV_CODEC_ID_H264, AVPixelFormat::AV_PIX_FMT_YUV420P).is_some());

        let mut asked = 0;
        for (adapter, device) in devices() {
            let small = unsafe { decoder_takes(&device, profile, format, 1920, 1080) };
            if small.is_err() {
                println!("{adapter}: no 10-bit HEVC decoder ({})", small.unwrap_err());
                continue;
            }
            asked += 1;
            let huge = unsafe { decoder_takes(&device, profile, format, 65536, 65536) };
            assert_eq!(huge.unwrap_err(), "its video decoder does not take frames of 65536 x 65536", "{adapter}");
            // The largest square this decoder takes, for the record.
            let largest = [3840u32, 4096, 4912, 5760, 6144, 7680, 8192, 16384]
                .into_iter()
                .filter(|&side| unsafe { decoder_takes(&device, profile, format, side, side) }.is_ok())
                .max();
            println!("{adapter}: 10-bit HEVC decoded up to {largest:?} square");
        }
        println!("{asked} adapter(s) with a 10-bit HEVC decoder");
    }
}
