// HDR output: the last stage of the colour stack of a clip that is rendered
// as HDR (`hdr_out.rs` on the Rust side, where the same arithmetic is written
// out in f64 and the reasons are given).
//
// The picture that comes in is the SDR one: codes 0 to 1, in Rec.709
// primaries or in P3. Each pixel:
//
//     x     = v ^ gamma                        light, 1 = SDR white
//     m     = max(x.r, x.g, x.b)
//     E(m)  = m + (peak / white - 1) * ((m - knee) / (1 - knee))^2   above the knee
//     nits  = x * E(m) / m * white             the picture's primaries
//     lit   = to_out * nits                    the primaries of what is written
//
// and then one of two encodings of `lit`: the PQ curve (what an HDR file
// holds, in P3), or the light over the peak as an sRGB code (what the
// preview shows: its window is shown as sRGB or as Display P3, so every
// level takes that share of the screen's light).
//
// The 16-bit variant is produced at pipeline-creation time by the usual
// `rgba8unorm, write` → `rgba16unorm, write` replacement.

struct HdrOutParams {
    // Rows of the matrix from the picture's primaries to those of what is
    // written (P3 for a file; the window's for a proof).
    to_out_r: vec4<f32>,
    to_out_g: vec4<f32>,
    to_out_b: vec4<f32>,
    white: f32,   // nits of the SDR picture's white
    peak:  f32,   // nits the display ends at
    knee:  f32,   // light, as a part of white, under which nothing moves
    gamma: f32,   // the curve an SDR file is shown on
    proof: f32,   // 1: the preview's encoding; 0: PQ
    pad0:  f32,
    pad1:  f32,
    pad2:  f32,
};

@group(0) @binding(0) var in_tex:  texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> u: HdrOutParams;

// SMPTE ST 2084, nits to signal.
fn pq(nits: vec3<f32>) -> vec3<f32> {
    let m1 = 0.1593017578125;
    let m2 = 78.84375;
    let c1 = 0.8359375;
    let c2 = 18.8515625;
    let c3 = 18.6875;
    let y = pow(max(nits, vec3<f32>(0.0)) / 10000.0, vec3<f32>(m1));
    return pow((vec3<f32>(c1) + c2 * y) / (vec3<f32>(1.0) + c3 * y), vec3<f32>(m2));
}

// IEC 61966-2-1 (sRGB), light (1 = the screen's white) to the code.
fn srgb(light: vec3<f32>) -> vec3<f32> {
    let l = clamp(light, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = 12.92 * l;
    let high = 1.055 * pow(l, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, l <= vec3<f32>(0.0031308));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let px = textureLoad(in_tex, vec2<i32>(gid.xy), 0);
    let x = pow(clamp(px.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(u.gamma));
    let m = max(x.r, max(x.g, x.b));
    let t = max(m - u.knee, 0.0) / (1.0 - u.knee);
    let spread = m + (u.peak / u.white - 1.0) * t * t;
    // (Black: x is zero, and so is what the gain multiplies.)
    let nits = x * (spread / max(m, 1e-6) * u.white);
    let lit = vec3<f32>(dot(u.to_out_r.xyz, nits), dot(u.to_out_g.xyz, nits), dot(u.to_out_b.xyz, nits));
    let held = pq(lit);
    let shown = srgb(lit / u.peak);
    let rgb = select(held, shown, vec3<bool>(u.proof > 0.5));
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), px.a));
}
