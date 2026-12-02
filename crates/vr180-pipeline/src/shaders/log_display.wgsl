// A log clip rendered for a display from its camera's curve and primaries,
// in the place a 3D LUT has in the stack (`log_display.rs` on the Rust
// side, where the same arithmetic is written out in f64 and the reasons are
// given).
//
// Each pixel:
//
//     scene = D(v)                       the camera's log curve, per channel
//     x     = to_picture * scene         the picture's primaries
//     c     = clamp(E(x), 0, 1)          each channel as the code of its light
//     the largest and the smallest of c through the neutral curve (what the
//     clip's LUT shows for a grey of that code); the middle channel keeps
//     its place between them, counted in scene light and laid out on the
//     display's light (codes ^ gamma).
//
// The curve is a straight toe joined to a logarithm (as in
// `log_exposure.wgsl`):
//
//     E(x) = lin_slope * x + lin_offset                     x <= lin_cut
//     E(x) = log_offset + log_scale * log10(x + log_bias)   x >  lin_cut
//
// The 16-bit variant is produced at pipeline-creation time by the usual
// `rgba8unorm, write` → `rgba16unorm, write` replacement.

struct LogDisplayParams {
    // Rows of the matrix from the camera's primaries to the picture's.
    to_picture_r: vec4<f32>,
    to_picture_g: vec4<f32>,
    to_picture_b: vec4<f32>,
    // lin_slope, lin_offset, lin_cut (scene value where the toe ends), code_cut (the code there)
    toe: vec4<f32>,
    // log_scale, log_offset, log_bias, the display gamma
    lg: vec4<f32>,
    // x = the last index of `neutral`
    table: vec4<f32>,
    // x = the neutral curve's sample: the shown code of a grey of each code, 0 to 1
    neutral: array<vec4<f32>, 1025>,
};

@group(0) @binding(0) var in_tex:  texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> u: LogDisplayParams;

const LN_10: f32 = 2.302585093;

fn decode(c: vec3<f32>) -> vec3<f32> {
    let toe = (c - vec3<f32>(u.toe.y)) / u.toe.x;
    let lg = exp((c - vec3<f32>(u.lg.y)) * (LN_10 / u.lg.x)) - vec3<f32>(u.lg.z);
    return select(lg, toe, c < vec3<f32>(u.toe.w));
}

fn encode(x: vec3<f32>) -> vec3<f32> {
    let toe = x * u.toe.x + vec3<f32>(u.toe.y);
    let lg = vec3<f32>(u.lg.y) + log(max(x + vec3<f32>(u.lg.z), vec3<f32>(1e-6))) * (u.lg.x / LN_10);
    return select(lg, toe, x <= vec3<f32>(u.toe.z));
}

// The neutral curve at a code: straight between its samples.
fn shown(code: f32) -> f32 {
    let pos = clamp(code, 0.0, 1.0) * u.table.x;
    let i = min(u32(floor(pos)), u32(u.table.x) - 1u);
    let t = pos - f32(i);
    let a = u.neutral[i].x;
    let b = u.neutral[i + 1u].x;
    return a + (b - a) * t;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let px = textureLoad(in_tex, vec2<i32>(gid.xy), 0);
    let scene = decode(clamp(px.rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
    let x = vec3<f32>(dot(u.to_picture_r.xyz, scene), dot(u.to_picture_g.xyz, scene), dot(u.to_picture_b.xyz, scene));
    let code = clamp(encode(x), vec3<f32>(0.0), vec3<f32>(1.0));
    let hi = max(code.r, max(code.g, code.b));
    let lo = min(code.r, min(code.g, code.b));
    let gamma = u.lg.w;
    let light_hi = pow(shown(hi), gamma);
    let light_lo = pow(shown(lo), gamma);
    // The light each channel's code stands for (what the picture holds of it).
    let held = decode(code);
    let ends = decode(vec3<f32>(hi, lo, lo));
    let span = ends.x - ends.y;
    let place = select(vec3<f32>(1.0), (held - vec3<f32>(ends.y)) / max(span, 1e-12), vec3<bool>(span > 1e-9));
    let light = vec3<f32>(light_lo) + clamp(place, vec3<f32>(0.0), vec3<f32>(1.0)) * (light_hi - light_lo);
    let rgb = pow(max(light, vec3<f32>(0.0)), vec3<f32>(1.0 / gamma));
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), px.a));
}
