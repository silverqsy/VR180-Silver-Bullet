// For `log_display.wgsl`: a clip whose maker states no primaries but a
// rendering for Rec.709 that is a matrix on the Rec.709 CODES of its light
// (GoPro GP-Log; `log_display.rs`, `maker_light`). In the variant that
// renders such a clip (`gpu::log_display_coded_wgsl`) the scene's light goes
// through `maker_light` ahead of the matrix to the picture's primaries,
// which is then the one from Rec.709. Everything else of the stage is that
// file's, and its uniform block is the same one.
//
// The matrix's rows are written in when the variant is made, from the
// constant the Rust side computes with.
//
// The Rec.709 curve is continued under zero by its mirror image, as xvYCC
// continues it: a code the matrix puts outside 0 to 1 is a colour outside
// Rec.709, and comes back as light under zero or above the peak.

const MAKER_R: vec3<f32> = ROW_OF_RED;
const MAKER_G: vec3<f32> = ROW_OF_GREEN;
const MAKER_B: vec3<f32> = ROW_OF_BLUE;

fn rec709_code(x: vec3<f32>) -> vec3<f32> {
    let a = abs(x);
    let low = 4.5 * a;
    let high = 1.099 * pow(a, vec3<f32>(0.45)) - vec3<f32>(0.099);
    return sign(x) * select(high, low, a < vec3<f32>(0.018));
}

fn rec709_light(v: vec3<f32>) -> vec3<f32> {
    let a = abs(v);
    let low = a / 4.5;
    let high = pow((a + vec3<f32>(0.099)) / 1.099, vec3<f32>(1.0 / 0.45));
    return sign(v) * select(high, low, a < vec3<f32>(0.081));
}

fn maker_light(scene: vec3<f32>) -> vec3<f32> {
    let c = rec709_code(scene);
    return rec709_light(vec3<f32>(dot(MAKER_R, c), dot(MAKER_G, c), dot(MAKER_B, c)));
}
