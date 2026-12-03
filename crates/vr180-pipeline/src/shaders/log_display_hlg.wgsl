// Hybrid Log-Gamma (ITU-R BT.2100) for `log_display.wgsl`: these two
// functions take the place of that file's `decode` and `encode` (its curve
// of a straight toe and a logarithm) in the variant that renders an HLG
// clip (`gpu::log_display_hlg_wgsl`). Everything else of the stage is that
// file's, and its uniform block is the same one: of the curve's fields only
// the display gamma is read here.
//
//     E(x) = sqrt(3 x)                  x <= 1/12
//     E(x) = a ln(12 x - b) + c         x >  1/12
//
// No light is code 0 and the peak, 1, is code 1. There is no code under
// black: light below zero (a colour the picture's primaries cannot hold) is
// code 0.

const HLG_A: f32 = 0.17883277;
const HLG_B: f32 = 0.28466892;
const HLG_C: f32 = 0.55991073;

fn decode(c: vec3<f32>) -> vec3<f32> {
    let low = c * c / 3.0;
    let high = (exp((c - vec3<f32>(HLG_C)) / HLG_A) + vec3<f32>(HLG_B)) / 12.0;
    return select(high, low, c <= vec3<f32>(0.5));
}

fn encode(x: vec3<f32>) -> vec3<f32> {
    let low = sqrt(3.0 * max(x, vec3<f32>(0.0)));
    let high = HLG_A * log(max(12.0 * x - vec3<f32>(HLG_B), vec3<f32>(1e-6))) + vec3<f32>(HLG_C);
    return select(high, low, x <= vec3<f32>(1.0 / 12.0));
}
