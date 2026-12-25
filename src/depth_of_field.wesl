//! Depth of field: a gather at half resolution, with what is nearer than the focus kept apart from
//! the rest, after Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare"
//! (SIGGRAPH 2014), and Abadie, "A Life of a Bokeh" (SIGGRAPH 2018).
//!
//! 1. `prepare` shrinks the image to half size with each pixel's blur radius, and finds the largest
//!    radii in each tile.
//! 2. `dilate` finds the largest radii that reach each tile from the tiles around it.
//! 3. `steady` averages the image over the last frames, if there are motion vectors, but keeps
//!    lasting lights sharp. A glint that is there in one frame and gone in the next would otherwise be a whole
//!    disc that flickers.
//! 4. `find_lights` takes small bright things out of the image: the gather's few samples would hit
//!    them in some pixels and miss them in others.
//! 5. `gather` makes two layers. The background is everything in focus or beyond, continued behind
//!    blurred things in the foreground. The foreground is everything nearer than the focus, with
//!    how much of each pixel it covers.
//! 6. `smooth_layers` averages out the gather's noise.
//! 7. `draw_light` adds the small bright things to the layers, each as an image of the aperture.
//! 8. `composite` puts the foreground over the background at full size. What is in focus is left
//!    alone, and what is almost in focus is blurred here, at full resolution.
//!
//! A blur radius is in pixels of the half size image, and signed: negative nearer than the focus,
//! positive beyond it.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

struct DepthOfField {
    /// The clip matrix's elements that turn depth into a distance: `z_axis.z`, `w_axis.z`,
    /// `z_axis.w` and `w_axis.w`.
    depth_from_view: vec4<f32>,
    focal_distance: f32,
    /// The blur's diameter as a fraction of the view's height, far beyond the focus, divided by the
    /// focal distance.
    blur_scale: f32,
    max_depth: f32,
    /// The largest blur radius, as a fraction of the view's width.
    max_blur: f32,
    samples: u32,
    /// Sides of the aperture, or 0 for a circle.
    blades: u32,
    /// How far the blades bow out, from 0 for straight to 1 for a circle.
    roundness: f32,
    /// In radians.
    rotation: f32,
}

/// Pixels of the half size image along each side of a tile. Must match `TILE_SIZE` in `lib.rs`.
const TILE: i32 = 8;
const PI: f32 = 3.14159265;
const GOLDEN_ANGLE: f32 = 2.39996323;

@group(0) @binding(0) var<uniform> settings: DepthOfField;
/// The image, at full size.
@group(0) @binding(1) var source: texture_2d<f32>;
@if(MULTISAMPLED)
@group(0) @binding(2) var depth: texture_depth_multisampled_2d;
@else
@group(0) @binding(2) var depth: texture_depth_2d;
/// The image at half size, with the blur radius in alpha.
@group(0) @binding(3) var half_image: texture_2d<f32>;
/// The largest blur radii of the foreground (x) and the background (y) in each tile, both positive.
@group(0) @binding(4) var tiles: texture_2d<f32>;
/// The background, with the radius it was blurred by in alpha.
@group(0) @binding(5) var background: texture_2d<f32>;
/// The foreground, multiplied by its coverage, which is in alpha.
@group(0) @binding(6) var foreground: texture_2d<f32>;
/// See `Layers`.
@group(0) @binding(10) var guessed: texture_2d<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@if(COMPUTE)
@group(0) @binding(8) var half_image_out: texture_storage_2d<rgba16float, write>;
@if(COMPUTE)
@group(0) @binding(9) var tiles_out: texture_storage_2d<rgba16float, write>;

/// The signed blur radius at a pixel of the full size image.
fn blur_radius(pixel: vec2<i32>) -> f32 {
    let size = vec2<i32>(textureDimensions(depth));
    let d = max(textureLoad(depth, clamp(pixel, vec2(0), size - 1), 0), 1e-9);
    let m = settings.depth_from_view;
    let z = min((m.y - d * m.w) / (m.x - d * m.z), settings.max_depth);
    // See `calculate_circle_of_confusion` in Bevy's `dof.wesl` for the derivation. It is the same
    // in an orthographic view, but for the division by distance.
    var diameter = settings.blur_scale * (z - settings.focal_distance);
    if m.w != 1.0 {
        diameter *= settings.focal_distance / z;
    }
    // Half for the radius, and half again for the half size image.
    let radius = diameter * f32(size.y) * 0.25;
    let largest = max_radius(size);
    return clamp(radius, -largest, largest);
}

fn max_radius(full_size: vec2<i32>) -> f32 {
    return settings.max_blur * f32(full_size.x) * 0.5;
}

/// Without this, one bad pixel would become a black or white disc.
fn finite(color: vec3<f32>) -> vec3<f32> {
    return clamp(color, vec3(0.0), vec3(65000.0));
}

/// A half size pixel of something small and bright.
struct Light {
    /// How much brighter it is than what is around it.
    color: vec3<f32>,
    radius: f32,
    position: vec2<f32>,
}

@if(COMPUTE)
@group(0) @binding(11) var<storage, read_write> found_lights: array<Light>;
/// The arguments of the draw of the lights, the second of which is how many there are.
@if(COMPUTE)
@group(0) @binding(12) var<storage, read_write> draw_arguments: array<atomic<u32>, 4>;
@if(!COMPUTE)
@group(0) @binding(13) var<storage, read> lights: array<Light>;

/// The half size image averaged over the last frames, with how bright it was around each pixel in
/// alpha.
@if(COMPUTE)
@group(0) @binding(14) var history: texture_2d<f32>;
@if(COMPUTE)
@group(0) @binding(16) var history_out: texture_storage_2d<rgba16float, write>;
/// How far each pixel moved since the last frame, as a fraction of the view.
@if(COMPUTE)
@group(0) @binding(15) var motion: texture_2d<f32>;

@if(COMPUTE)
var<workgroup> radii: array<f32, 64>;

@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn prepare(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
    @builtin(workgroup_id) tile: vec3<u32>,
) {
    let size = vec2<i32>(textureDimensions(source));
    let texel = vec2<i32>(id.xy);
    var colors: array<vec3<f32>, 4>;
    var blurs: array<f32, 4>;
    for (var i = 0; i < 4; i++) {
        let pixel = min(texel * 2 + vec2(i & 1, i >> 1), size - 1);
        colors[i] = finite(textureLoad(source, pixel, 0).rgb);
        blurs[i] = blur_radius(pixel);
    }
    // Of the four pixels, keep the nearest and those blurred like it, so that a texel at an
    // object's edge isn't a mix of the object and what is behind it. The more they are blurred, the
    // less alike they need to be: small lights would gain light by not being averaged with what is
    // behind them.
    let nearest = min(min(blurs[0], blurs[1]), min(blurs[2], blurs[3]));
    var sum = vec4(0.0);
    for (var i = 0; i < 4; i++) {
        sum += vec4(colors[i], 1.0) * saturate(1.5 - abs(blurs[i] - nearest) / max(abs(nearest), 1.0));
    }
    if all(texel < vec2<i32>(textureDimensions(half_image_out))) {
        textureStore(half_image_out, texel, vec4(sum.rgb / sum.a, nearest));
    }

    radii[index] = nearest;
    workgroupBarrier();
    if index == 0u {
        var largest = vec2(0.0);
        for (var i = 0; i < 64; i++) {
            largest = max(largest, vec2(-radii[i], radii[i]));
        }
        textureStore(tiles_out, vec2<i32>(tile.xy), vec4(largest, 0.0, 0.0));
    }
}

/// Samples the history with a Catmull-Rom filter, as a linear one would blur it a bit more every
/// frame. This leaves out the corners, which hardly count, after Jimenez, "Filmic SMAA" (SIGGRAPH
/// 2016).
@if(COMPUTE)
fn sample_history(uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(history));
    let position = uv * size;
    let center = floor(position - 0.5) + 0.5;
    let f = position - center;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    // The middle two are one linear sample between them.
    let w12 = w1 + w2;
    let before = (center - 1.0) / size;
    let middle = (center + w2 / w12) / size;
    let after = (center + 2.0) / size;
    let sum = textureSampleLevel(history, linear_sampler, middle, 0.0) * w12.x * w12.y
        + textureSampleLevel(history, linear_sampler, vec2(before.x, middle.y), 0.0) * w0.x * w12.y
        + textureSampleLevel(history, linear_sampler, vec2(after.x, middle.y), 0.0) * w3.x * w12.y
        + textureSampleLevel(history, linear_sampler, vec2(middle.x, before.y), 0.0) * w12.x * w0.y
        + textureSampleLevel(history, linear_sampler, vec2(middle.x, after.y), 0.0) * w12.x * w3.y;
    return sum / (w12.x * w12.y + (w0.x + w3.x) * w12.y + w12.x * (w0.y + w3.y));
}

@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn steady(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(half_image));
    let texel = vec2<i32>(id.xy);
    if any(texel >= size) {
        return;
    }
    let center = textureLoad(half_image, texel, 0);

    var low = vec4(center.rgb, 1e9);
    var high = vec4(center.rgb, 0.0);
    var now = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let at = clamp(texel + vec2(x, y), vec2(0), size - 1);
            let s = textureLoad(half_image, at, 0);
            let bright = luminance(s.rgb);
            now += bright / 25.0;
            low.a = min(low.a, bright);
            high.a = max(high.a, bright);
            // Closer, and at a like distance, as what is beside a thing isn't what it looks like.
            if max(abs(x), abs(y)) < 2 && abs(s.a - center.a) < max(abs(center.a) * 0.25, 1.0) {
                low = vec4(min(low.rgb, s.rgb), low.a);
                high = vec4(max(high.rgb, s.rgb), high.a);
            }
        }
    }

    // The motion of the nearest of the four pixels, which is what `prepare` kept.
    let full_size = vec2<i32>(textureDimensions(motion));
    var moved = vec2(0.0);
    var nearest = 1e9;
    for (var i = 0; i < 4; i++) {
        let pixel = min(texel * 2 + vec2(i & 1, i >> 1), full_size - 1);
        let radius = blur_radius(pixel);
        if radius < nearest {
            nearest = radius;
            moved = textureLoad(motion, pixel, 0).xy;
        }
    }
    let uv = (vec2<f32>(texel) + 0.5) / vec2<f32>(size) - moved;
    if any(uv < vec2(0.0)) || any(uv > vec2(1.0)) {
        textureStore(half_image_out, texel, center);
        textureStore(history_out, texel, vec4(center.rgb, now));
        return;
    }

    // What isn't like anything here now has changed or was covered.
    let before = clamp(sample_history(uv), low, high);
    let average = mix(vec4(center.rgb, now), before, 0.9);
    textureStore(history_out, texel, average);

    // The average is resampled every frame, which smears small things. So what is small and bright,
    // and was here before too, is left as it is now, but for how bright the area is.
    var brightest_before = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = uv + vec2(f32(x), f32(y)) * 1.5 / vec2<f32>(size);
            let s = textureSampleLevel(history, linear_sampler, at, 0.0);
            brightest_before = max(brightest_before, luminance(s.rgb));
        }
    }
    // Brighter than white, too, as an edge between black and white is no light.
    let stands_out = smoothstep(4.0, 8.0, high.a / (low.a + 0.02)) * smoothstep(4.0, 8.0, high.a);
    let was_here = smoothstep(0.2, 0.4, brightest_before / max(high.a, 1e-4));
    let gain = min((average.a + 1e-4) / (now + 1e-4), 2.0);
    let color = mix(average.rgb, center.rgb * gain, stands_out * was_here);
    textureStore(half_image_out, texel, vec4(color, center.a));
}

@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn dilate(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = vec2<i32>(textureDimensions(tiles));
    let tile = vec2<i32>(id.xy);
    if any(tile >= count) {
        return;
    }
    let reach = i32(ceil(max_radius(vec2<i32>(textureDimensions(source))) / f32(TILE)));
    var largest = vec2(0.0);
    for (var y = -reach; y <= reach; y++) {
        for (var x = -reach; x <= reach; x++) {
            let radii = textureLoad(tiles, clamp(tile + vec2(x, y), vec2(0), count - 1), 0).xy;
            // The gap between the two tiles.
            let gap = f32((max(abs(x), abs(y)) - 1) * TILE);
            largest = select(largest, max(largest, radii), radii > vec2(gap));
        }
    }
    textureStore(tiles_out, tile, vec4(largest, 0.0, 0.0));
}

/// The distance from the aperture's center to its edge, in a direction, for an aperture with the
/// area of a circle of radius 1.
fn aperture_edge(angle: f32) -> f32 {
    if settings.blades < 3u {
        return 1.0;
    }
    let half_side = PI / f32(settings.blades);
    let turn = angle - settings.rotation;
    let from_middle = turn - 2.0 * half_side * floor(turn / (2.0 * half_side)) - half_side;
    let same_area = sqrt(half_side / (sin(half_side) * cos(half_side)));
    let straight = same_area * cos(half_side) / cos(from_middle);
    return mix(straight, 1.0, settings.roundness);
}

/// Interleaved gradient noise. The same every frame, as not every camera has temporal
/// antialiasing to average it out.
fn noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

/// How much of something with this blur radius is in the foreground layer.
fn in_foreground(radius: f32) -> f32 {
    return smoothstep(1.0, 2.0, -radius);
}

/// Whether a blur radius in the foreground is large enough, next to the largest there, to be of
/// something as near.
fn is_nearer(radius: f32, largest: f32) -> f32 {
    return smoothstep(0.4, 0.8, radius / largest);
}

struct Layers {
    @location(0) background: vec4<f32>,
    @location(1) foreground: vec4<f32>,
    /// How much of the background here is a guess from around it: all of it behind something
    /// blurred, and less and less with distance outside its edge. See `continue_background`.
    @location(2) guessed: f32,
}

fn luminance(color: vec3<f32>) -> f32 {
    return dot(color, vec3(0.2126, 0.7152, 0.0722));
}

@if(COMPUTE)
@compute @workgroup_size(8, 8, 1)
fn find_lights(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(textureDimensions(half_image));
    let pixel = vec2<i32>(id.xy);
    if any(pixel >= size) {
        return;
    }
    let center = textureLoad(half_image, pixel, 0);
    var kept = center.rgb;
    let large_enough = smoothstep(2.0, 3.0, abs(center.a));
    if large_enough > 0.0 {
        // What is around it, half a blur radius away. That is further than the gather's samples are
        // apart, so anything small enough to give noise is well inside. This doesn't count other
        // bright things much, or things blurred differently unless there is nothing else.
        let apart = max(abs(center.a) * 0.5, 3.0);
        var sum = vec4(center.rgb, 1.0) * 1e-6;
        for (var i = 0; i < 8; i++) {
            let angle = f32(i) * PI / 4.0;
            let offset = vec2<i32>(round(vec2(cos(angle), sin(angle)) * apart));
            let s = textureLoad(half_image, clamp(pixel + offset, vec2(0), size - 1), 0);
            let alike = saturate(1.5 - abs(s.a - center.a) / abs(center.a)) + 0.05;
            let bright = luminance(s.rgb);
            sum += vec4(s.rgb, 1.0) * alike / (1.0 + bright * bright);
        }
        let around = sum.rgb / sum.a;
        let excess = max(center.rgb - around, vec3(0.0));
        let contrast = luminance(excess) / (luminance(around) + 0.02);
        let share = large_enough * smoothstep(1.0, 3.0, contrast);
        if share > 0.0 {
            let index = atomicAdd(&draw_arguments[1], 1u);
            if index < arrayLength(&found_lights) {
                let light = excess * share;
                kept -= light;
                found_lights[index] = Light(light, center.a, vec2<f32>(pixel) + 0.5);
            } else {
                // No room: leave it to the gather.
                atomicSub(&draw_arguments[1], 1u);
            }
        }
    }
    textureStore(half_image_out, pixel, vec4(kept, center.a));
}

@if(!COMPUTE)
struct LightVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) from_center: vec2<f32>,
    @location(1) @interpolate(flat) index: u32,
}

@if(!COMPUTE)
@vertex
fn light_vertex(
    @builtin(vertex_index) corner: u32,
    @builtin(instance_index) index: u32,
) -> LightVertex {
    let light = lights[index];
    // The corners of the widest aperture, a triangle, are 1.56 times as far as a circle's edge.
    let reach = abs(light.radius) * select(1.0, 1.56, settings.blades >= 3u) + 1.0;
    var out: LightVertex;
    out.index = index;
    out.from_center = (vec2(f32(corner & 1u), f32(corner >> 1u)) * 2.0 - 1.0) * reach;
    let uv = (light.position + out.from_center) / vec2<f32>(textureDimensions(half_image));
    out.position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return out;
}

@if(!COMPUTE)
struct LitLayers {
    @location(0) background: vec4<f32>,
    @location(1) foreground: vec4<f32>,
}

/// Draws a light as an image of the aperture, added to its layer.
@if(!COMPUTE)
@fragment
fn draw_light(in: LightVertex) -> LitLayers {
    let light = lights[in.index];
    let radius = abs(light.radius);
    let beyond = light.radius > 0.0;
    // As in `gather`: up is negative on screen, and beyond the focus the image is upside down.
    let direction = select(in.from_center, -in.from_center, !beyond);
    let edge = aperture_edge(atan2(-direction.y, direction.x));
    var reach = radius;
    if beyond {
        // Cut off by what is in front of it, but for blurred things in the foreground, which are
        // drawn over the whole background.
        let own = textureLoad(half_image, vec2<i32>(in.position.xy), 0).a;
        reach = mix(clamp(own, 0.0, radius), radius, in_foreground(own));
    }
    let inside = saturate(reach * edge - length(in.from_center) + 0.5) * saturate(reach);
    let color = vec4(light.color * inside / (PI * radius * radius), 0.0);
    return LitLayers(select(vec4(0.0), color, beyond), select(color, vec4(0.0), beyond));
}

/// What is behind the foreground isn't in the image. This guesses it, as an average of the pixels
/// around, except those as near as `nearness`, their blur radius. The closest count the most, by far.
///
/// It is continuous in position, across the edges of what it leaves out too. So that no line shows
/// where the guess begins, the pixels outside such an edge fade to it before the edge.
fn continue_background(position: vec2<f32>, nearness: f32, turn: f32, jitter: f32) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(half_image));
    let own = textureLoad(half_image, vec2<i32>(position), 0);
    var sum = vec4(own.rgb, 1.0) * 1e-9;
    for (var i = 0u; i < settings.samples; i++) {
        let angle = f32(i) * GOLDEN_ANGLE + turn;
        // Evenly spread over distances, so denser near this pixel.
        let distance = (f32(i) + jitter) / f32(settings.samples) * (nearness + 3.0);
        let offset = vec2(cos(angle), sin(angle)) * distance;
        let at = clamp(vec2<i32>(floor(position + offset)), vec2(0), size - 1);
        let s = textureLoad(half_image, at, 0);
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
    let size = vec2<i32>(textureDimensions(half_image));
    let center = textureLoad(half_image, pixel, 0);
    let largest = textureLoad(tiles, pixel / TILE, 0).xy;
    var out: Layers;
    out.background = vec4(center.rgb, max(center.a, 0.0));
    out.foreground = vec4(0.0);
    out.guessed = 0.0;

    let background_radius = center.a;
    let foreground_radius = largest.x;
    let blur_background = background_radius > 0.5;
    let blur_foreground = foreground_radius > 0.5;
    if !blur_background && !blur_foreground {
        return out;
    }

    let turn = noise(in.position.xy) * 2.0 * PI;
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
        let edge = aperture_edge(angle);
        // Up is negative on screen.
        let point = vec2(cos(angle), -sin(angle)) * along * edge;
        // The spiral puts as many points in a narrow direction as in a wide one.
        let share = edge * edge;

        // The image of the aperture is upside down beyond the focus, and upright nearer than it.
        if blur_background {
            let at = clamp(vec2<i32>(floor(in.position.xy - point * background_radius)), vec2(0), size - 1);
            let s = textureLoad(half_image, at, 0);
            let distance = along * background_radius;
            // Light from something beyond this pixel is cut off by this pixel's own surface, so it
            // spreads here only as wide as this pixel's blur does.
            let radius = min(max(s.a, 0.0), background_radius);
            let weight = saturate(radius - distance + 0.5) / max(radius * radius, 0.5);
            behind += vec4(s.rgb, 1.0) * weight * share * (1.0 - in_foreground(s.a)) * PI / count;
        }
        if blur_foreground {
            let at = clamp(vec2<i32>(floor(in.position.xy + point * foreground_radius)), vec2(0), size - 1);
            let s = textureLoad(half_image, at, 0);
            let radius = max(-s.a, 0.5);
            let distance = along * foreground_radius;
            let reaches = saturate(radius - distance + 0.5) * in_foreground(s.a);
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

    // One surface that passes from near to far has some of each, adding up to all of the pixel.
    // Past that, the farther part is covered.
    nearer /= max(nearer.a, 1.0);
    let left = min(farther.a, 1.0 - nearer.a);
    out.foreground = nearer + farther * left / max(farther.a, 1e-6);

    // Covered by something nearer than what this pixel shows, or showing the foreground itself.
    let covered = nearer.a * (1.0 - is_nearer(-center.a, foreground_radius));
    let outside = smoothstep(0.0, 0.4, covered);
    out.guessed = max(outside, in_foreground(center.a + 1.0));
    if out.guessed > 0.0 {
        let nearness = max(mix(-center.a, foreground_radius, outside), 1.0);
        let guess = continue_background(in.position.xy, nearness, turn, jitter);
        out.background = vec4(mix(out.background.rgb, guess, out.guessed), max(out.background.a, out.guessed * 4.0));
    }
    return out;
}

@fragment
fn smooth_layers(in: FullscreenVertexOutput) -> Layers {
    let pixel = vec2<i32>(in.position.xy);
    let size = vec2<i32>(textureDimensions(background));
    let center = textureLoad(background, pixel, 0);
    var out: Layers;
    out.background = center;
    out.foreground = textureLoad(foreground, pixel, 0);
    out.guessed = textureLoad(guessed, pixel, 0).r;
    let largest = textureLoad(tiles, pixel / TILE, 0).xy;
    if max(center.a, largest.x) < 1.0 {
        return out;
    }
    var behind = vec4(center.rgb, 1.0);
    var front = vec4(0.0);
    var guess = 0.0;
    // Small blurs have little noise, and would be widened.
    let smoothing = smoothstep(1.0, 4.0, largest.x);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = clamp(pixel + vec2(x, y), vec2(0), size - 1);
            front += textureLoad(foreground, at, 0);
            guess += textureLoad(guessed, at, 0).r;
            if x != 0 || y != 0 {
                let b = textureLoad(background, at, 0);
                behind += vec4(b.rgb, 1.0) * smoothstep(1.0, 4.0, min(b.a, center.a));
            }
        }
    }
    out.background = vec4(behind.rgb / behind.a, center.a);
    out.guessed = mix(out.guessed, guess / 9.0, smoothing);
    out.foreground = mix(out.foreground, front / 9.0, smoothing);
    return out;
}

/// Blurs what is almost in focus, by up to a few pixels, at full resolution.
fn slight_blur(pixel: vec2<i32>, sharp: vec3<f32>, radius: f32) -> vec3<f32> {
    if abs(radius) < 0.25 {
        return sharp;
    }
    let size = vec2<i32>(textureDimensions(source));
    // In pixels of the full size image.
    let reach = min(abs(radius) * 2.0, 4.0);
    var sum = vec4(sharp, 1.0);
    for (var i = 0; i < 12; i++) {
        let along = select(0.55, 0.95, i >= 4) * reach;
        let angle = select(f32(i) * PI / 2.0 + PI / 4.0, f32(i) * PI / 4.0, i >= 4);
        let at = clamp(pixel + vec2<i32>(round(vec2(cos(angle), sin(angle)) * along)), vec2(0), size - 1);
        let other = blur_radius(at);
        let spread = min(abs(other) * 2.0, reach);
        // Something much nearer is in the foreground layer, which goes over this.
        let not_nearer = saturate(2.0 + other / max(-radius, 1.0));
        sum += vec4(finite(textureLoad(source, at, 0).rgb), 1.0) * saturate(spread - along + 0.5) * not_nearer;
    }
    return sum.rgb / sum.a;
}

@fragment
fn composite(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.position.xy);
    let original = textureLoad(source, pixel, 0);
    let largest = textureLoad(tiles, pixel / (TILE * 2), 0).xy;
    if max(largest.x, largest.y) < 0.125 {
        return original;
    }
    let radius = blur_radius(pixel);
    // How much of the half size background to use: where it is blurred, and where it is guessed.
    let blurred = max(
        max(smoothstep(1.0, 2.0, radius), smoothstep(2.0, 3.0, -radius)),
        textureSampleLevel(guessed, linear_sampler, in.uv, 0.0).r,
    );
    var color = original.rgb;
    if blurred < 1.0 {
        color = slight_blur(pixel, original.rgb, radius);
    }
    if blurred > 0.0 {
        // Bilinear, without the texels that aren't blurred: those are of something in focus.
        let size = vec2<i32>(textureDimensions(background));
        let corner = in.position.xy * 0.5 - 0.5;
        let f = fract(corner);
        var sum = vec4(0.0);
        for (var i = 0; i < 4; i++) {
            let offset = vec2(i & 1, i >> 1);
            let b = textureLoad(background, clamp(vec2<i32>(floor(corner)) + offset, vec2(0), size - 1), 0);
            let w = mix(1.0 - f, f, vec2<f32>(offset));
            sum += vec4(b.rgb, 1.0) * (w.x * w.y + 1e-3) * (smoothstep(0.0, 1.0, b.a) + 1e-3);
        }
        color = mix(color, sum.rgb / sum.a, blurred);
    }
    let front = textureSampleLevel(foreground, linear_sampler, in.uv, 0.0);
    return vec4(color * (1.0 - front.a) + front.rgb, original.a);
}
