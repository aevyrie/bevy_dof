//! Puts the foreground over the background at full size. What is in focus is left alone, and what is
//! almost in focus is blurred here, at full resolution.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_render::maths::HALF_PI;
import package::utils::{
    DepthOfField, TILE_SIZE, blur_radius, disc_coverage, finite, full_size_pixel,
    is_foreground_only,
};

@group(0) @binding(0) var<uniform> settings: DepthOfField;
@group(0) @binding(1) var source: texture_2d<f32>;
@if(MULTISAMPLED)
@group(0) @binding(2) var depth: texture_depth_multisampled_2d;
@else
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var tiles: texture_2d<f32>;
@group(0) @binding(4) var background: texture_2d<f32>;
@group(0) @binding(5) var foreground: texture_2d<f32>;
@group(0) @binding(6) var guessed: texture_2d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;

/// The largest blur radius, in half size pixels, that isn't noticed.
const UNNOTICED_RADIUS: f32 = 0.125;

/// Blurs what is almost in focus, by up to a few pixels, at full resolution.
fn slight_blur(position: vec2<f32>, sharp: vec3<f32>, radius: f32) -> vec3<f32> {
    let amount = smoothstep(UNNOTICED_RADIUS, 2.0 * UNNOTICED_RADIUS, abs(radius));
    if amount == 0.0 {
        return sharp;
    }
    let origin = vec2<f32>(settings.viewport.xy);
    let last = vec2<f32>(settings.viewport.zw) - 0.5;
    // In pixels of the full size image.
    let reach = min(abs(radius) * 2.0, 4.0);
    var sum = vec4(sharp, 1.0);
    // Two rings, of 4 and 8 samples.
    for (var i = 0; i < 12; i++) {
        let is_outer = i >= 4;
        let distance = select(0.55, 0.95, is_outer) * reach;
        let angle = select(f32(i) * HALF_PI + HALF_PI * 0.5, f32(i) * HALF_PI * 0.5, is_outer);
        // Interpolated between pixels, as whole ones would make the blur grow in visible steps.
        let at = clamp(position + vec2(cos(angle), sin(angle)) * distance, vec2(0.5), last);
        let uv = (origin + at) / vec2<f32>(textureDimensions(source));
        let color = finite(textureSampleLevel(source, linear_sampler, uv, 0.0).rgb);
        let pixel = full_size_pixel(settings, vec2<i32>(at));
        let other = blur_radius(settings, textureLoad(depth, pixel, 0));
        let spread = min(abs(other) * 2.0, reach);
        // Something much nearer is in the foreground layer, which goes over this.
        let not_nearer = saturate(2.0 + other / max(-radius, 1.0));
        sum += vec4(color, 1.0) * disc_coverage(spread, distance) * not_nearer;
    }
    return mix(sharp, sum.rgb / sum.a, amount);
}

/// The background at a position in the half size image, interpolated without the texels that aren't
/// blurred: those are of something in focus.
fn blurred_background(position: vec2<f32>) -> vec3<f32> {
    let last = vec2<i32>(textureDimensions(background)) - 1;
    let corner = position - 0.5;
    let f = fract(corner);
    var sum = vec4(0.0);
    for (var i = 0; i < 4; i++) {
        let offset = vec2(i & 1, i >> 1);
        let s = textureLoad(background, clamp(vec2<i32>(floor(corner)) + offset, vec2(0), last), 0);
        let w = mix(1.0 - f, f, vec2<f32>(offset));
        // If none are blurred, all count.
        sum += vec4(s.rgb, 1.0) * (w.x * w.y + 1e-3) * (smoothstep(0.0, 1.0, s.a) + 1e-3);
    }
    return sum.rgb / sum.a;
}

@fragment
fn composite(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let original = textureLoad(source, vec2<i32>(in.position.xy), 0).rgb;
    let position = in.position.xy - vec2<f32>(settings.viewport.xy);
    let pixel = vec2<i32>(position);
    let largest = textureLoad(tiles, pixel / (TILE_SIZE * 2), 0).xy;
    if max(largest.x, largest.y) < UNNOTICED_RADIUS {
        return vec4(original, 1.0);
    }

    let radius = blur_radius(settings, textureLoad(depth, vec2<i32>(in.position.xy), 0));
    let half_position = position * 0.5;
    let half_uv = half_position / vec2<f32>(textureDimensions(background));
    // How much of the half size background to use: where it is blurred, and where it is guessed.
    let blurred = max(
        max(smoothstep(1.0, 2.0, radius), is_foreground_only(radius)),
        textureSampleLevel(guessed, linear_sampler, half_uv, 0.0).r,
    );
    var color = finite(original);
    if blurred < 1.0 {
        color = slight_blur(position, color, radius);
    }
    if blurred > 0.0 {
        color = mix(color, blurred_background(half_position), blurred);
    }
    let front = textureSampleLevel(foreground, linear_sampler, half_uv, 0.0);
    // Opaque, as in Bevy's: what blurs past an object's edge would be lost where a camera's image is
    // blended over another's.
    return vec4(finite(color * (1.0 - front.a) + front.rgb), 1.0);
}
