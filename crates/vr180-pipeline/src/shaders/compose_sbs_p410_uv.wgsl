// SBS RGBA16 → P410 UV plane (4:4:4 — a chroma sample for every pixel).
//
// One thread per output UV pixel, which is one pixel of the full-res
// image: nothing is averaged (the P210 variant averages a horizontal pair,
// the P010 one a 2×2 block). Computes Cb/Cr in 10-bit video range and
// writes interleaved U V to Rg16Unorm at the top 10 bits. Used to feed the
// VideoToolbox ProRes encoder true 4:4:4 for ProRes 4444.

@group(0) @binding(0) var left_tex:  texture_2d<f32>;
@group(0) @binding(1) var right_tex: texture_2d<f32>;
@group(0) @binding(2) var uv_out:    texture_storage_2d<rg16unorm, write>;

// `full_range` (0 = video/limited [64,960], 1 = full [0,1023]).
struct Uniforms { eye_w: u32, full_range: u32, _pad1: u32, _pad2: u32, }
@group(0) @binding(3) var<uniform> u: Uniforms;

const CHROMA_SCALE: f32 = 64.0 / 65535.0;

fn rgb_to_uv10_videorange(r: f32, g: f32, b: f32) -> vec2<f32> {
    // Rec.709 chroma: Cb = (B' - Y') / 1.8556, Cr = (R' - Y') / 1.5748.
    // Output in [0,1] then mapped to [64, 960] for 10-bit video range.
    let cb_norm = -0.114572 * r - 0.385428 * g + 0.5 * b + 0.5;
    let cr_norm =  0.5 * r - 0.454153 * g - 0.045847 * b + 0.5;
    if (u.full_range != 0u) {
        // Full range: [0,1] → [0, 1023], chroma centered at 512.
        return vec2<f32>(cb_norm * 1023.0, cr_norm * 1023.0);
    }
    let cb10 = 64.0 + cb_norm * (960.0 - 64.0);
    let cr10 = 64.0 + cr_norm * (960.0 - 64.0);
    return vec2<f32>(cb10, cr10);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let uv_dim = textureDimensions(uv_out);
    if (gid.x >= uv_dim.x || gid.y >= uv_dim.y) { return; }

    // The eye this column belongs to, and the column inside it.
    let eye_w = u.eye_w;
    let is_right = gid.x >= eye_w;
    let local_x = select(gid.x, gid.x - eye_w, is_right);
    let p = select(
        textureLoad(left_tex,  vec2<i32>(i32(local_x), i32(gid.y)), 0),
        textureLoad(right_tex, vec2<i32>(i32(local_x), i32(gid.y)), 0),
        is_right,
    );
    // Whole codes: the encoder reads the top ten bits only (see the luma pass).
    let uv10 = floor(rgb_to_uv10_videorange(p.r, p.g, p.b) + vec2<f32>(0.5));
    textureStore(uv_out, vec2<i32>(i32(gid.x), i32(gid.y)),
        vec4<f32>(uv10.x * CHROMA_SCALE, uv10.y * CHROMA_SCALE, 0.0, 0.0));
}
