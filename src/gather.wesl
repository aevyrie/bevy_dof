//! Blurs the half size image into two layers, with what is nearer than the focus apart from the rest.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::utils::interleaved_gradient_noise;
import bevy_render::maths::{PI, PI_2};
import package::layers::Layers;
import package::utils::{
    DepthOfField, FOREGROUND_START, GOLDEN_ANGLE, SMOOTHED_RADII, TILE_SIZE, aperture_edge,
    disc_coverage, in_foreground, is_foreground_only,
};

@group(0) @binding(0) var<uniform> settings: DepthOfField;
@group(0) @binding(1) var half_image: texture_2d<f32>;
@group(0) @binding(2) var tiles: texture_2d<f32>;

/// The same every frame, as not every camera has temporal antialiasing to average it out.
fn noise(pixel: vec2<f32>) -> f32 {
    return interleaved_gradient_noise(pixel, 0u);
}

/// The half size image at a position, or its nearest pixel inside.
fn half_image_at(position: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(half_image));
    return textureLoad(half_image, clamp(vec2<i32>(floor(position)), vec2(0), size - 1), 0);
}

/// Whether a blur radius in the foreground is large enough, next to the largest there, to be of
/// something as near.
fn is_nearer(radius: f32, largest: f32) -> f32 {
    return smoothstep(0.4, 0.8, radius / largest);
}

/// What is behind the foreground isn't in the image. This guesses it, as an average of the pixels
/// around, except those as near as `nearness`, their blur radius. The closest count the most, by far.
///
/// It is continuous in position, across the edges of what it leaves out too. So that no line shows
/// where the guess begins, the pixels outside such an edge fade to it before the edge.
fn continue_background(position: vec2<f32>, nearness: f32, turn: f32, jitter: f32) -> vec3<f32> {
    let own = textureLoad(half_image, vec2<i32>(position), 0);
    var sum = vec4(own.rgb, 1.0) * 1e-9;
    for (var i = 0u; i < settings.samples; i++) {
        let angle = f32(i) * GOLDEN_ANGLE + turn;
        // Evenly spread over distances, so denser near this pixel.
        let distance = (f32(i) + jitter) / f32(settings.samples) * (nearness + 3.0);
        let offset = vec2(cos(angle), sin(angle)) * distance;
        let s = half_image_at(position + offset);
        // No finer than the blur of what is averaged.
        let softness = 2.0 + s.a * s.a;
        let falloff = softness + distance * distance;
        let weight = distance / (falloff * falloff);
        sum += vec4(s.rgb, 1.0) * weight * (1.0 - is_nearer(-s.a, nearness));
    }
    return sum.rgb / sum.a;
}

@fragment
fn gather(in: FullscreenVertexOutput) -> Layers {
    let pixel = vec2<i32>(in.position.xy);
    let center = textureLoad(half_image, pixel, 0);
    let largest = textureLoad(tiles, pixel / TILE_SIZE, 0).xy;
    var out: Layers;
    out.background = vec4(center.rgb, max(center.a, 0.0));
    out.foreground = vec4(0.0);
    out.guessed = 0.0;

    let background_radius = center.a;
    let foreground_radius = largest.x;
    let blur_background = background_radius > 0.5;
    let blur_foreground = foreground_radius > FOREGROUND_START;
    if !blur_background && !blur_foreground {
        return out;
    }

    let turn = noise(in.position.xy) * PI_2;
    // Unrelated to the turn.
    let jitter = noise(in.position.yx + 37.0);
    let count = f32(settings.samples);
    var behind = vec4(center.rgb, 1.0) * PI / (count * max(background_radius * background_radius, 0.5));
    // The foreground in two parts, so that the nearer can cover the farther.
    var nearer = vec4(0.0);
    var farther = vec4(0.0);
    for (var i = 0u; i < settings.samples; i++) {
        // Points spread evenly over the aperture, on a spiral.
        let angle = f32(i) * GOLDEN_ANGLE + turn;
        let along = sqrt((f32(i) + jitter) / count);
        let edge = aperture_edge(settings, angle);
        // Up is negative on screen.
        let point = vec2(cos(angle), -sin(angle)) * along * edge;
        // The spiral puts as many points in a narrow direction as in a wide one.
        let share = edge * edge;

        // The image of the aperture is upright beyond the focus, and upside down nearer than it.
        if blur_background {
            let s = half_image_at(in.position.xy - point * background_radius);
            let distance = along * background_radius;
            // Light from something beyond this pixel is cut off by this pixel's own surface, so it
            // spreads here only as wide as this pixel's blur does.
            let radius = min(max(s.a, 0.0), background_radius);
            let weight = disc_coverage(radius, distance) / max(radius * radius, 0.5);
            behind += vec4(s.rgb, 1.0) * weight * share * (1.0 - in_foreground(s.a)) * PI / count;
        }
        if blur_foreground {
            let s = half_image_at(in.position.xy + point * foreground_radius);
            let radius = max(-s.a, 0.5);
            let distance = along * foreground_radius;
            let reaches = disc_coverage(radius, distance) * in_foreground(s.a);
            // Its light is spread over its disc, and this point stands for a part of the kernel's.
            let spread = foreground_radius * foreground_radius / (radius * radius * count);
            let light = vec4(s.rgb, 1.0) * reaches * share * spread;
            let near = is_nearer(radius, foreground_radius);
            nearer += light * near;
            farther += light * (1.0 - near);
        }
    }
    if blur_background {
        out.background = vec4(behind.rgb / behind.a, background_radius);
    }
    if !blur_foreground {
        return out;
    }

    // One surface that passes from near to far has some of each, adding up to all of the pixel.
    // Past that, the farther part is covered.
    nearer /= max(nearer.a, 1.0);
    let left = min(farther.a, 1.0 - nearer.a);
    out.foreground = nearer + farther * left / max(farther.a, 1e-6);

    // Covered by something nearer than what this pixel shows, or showing the foreground itself.
    let covered = nearer.a * (1.0 - is_nearer(-center.a, foreground_radius));
    let outside = smoothstep(0.0, 0.4, covered);
    out.guessed = max(outside, is_foreground_only(center.a));
    if out.guessed > 0.0 {
        let nearness = max(mix(-center.a, foreground_radius, outside), 1.0);
        let guess = continue_background(in.position.xy, nearness, turn, jitter);
        // The guess is noisy too, so blurred enough to be smoothed.
        let blurred_by = max(out.background.a, out.guessed * SMOOTHED_RADII.y);
        out.background = vec4(mix(out.background.rgb, guess, out.guessed), blurred_by);
    }
    return out;
}
