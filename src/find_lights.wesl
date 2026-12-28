//! Extracts small bright lights from the image to draw them as sprites, as in [Abadie18], because
//! `gather` hits them in some pixels and misses them in others.
//!
//! [Abadie18]: https://advances.realtimerendering.com/s2018/

import bevy_render::maths::PI;
import package::utils::{
    DepthOfField, LIGHT_CONTRAST, MIN_BRIGHTNESS, MIN_FULL_SIZE_RADIUS, luminance,
};
import package::light::Light;

/// Must match `DrawIndirectArgs` in wgpu.
struct DrawArguments {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var downsampled_image: texture_2d<f32>;
@group(0) @binding(1) var image_without_lights: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<storage, read_write> lights: array<Light>;
@group(0) @binding(3) var<storage, read_write> draw_arguments: DrawArguments;
@group(0) @binding(4) var<uniform> settings: DepthOfField;

/// The noise of fainter discs isn't visible, but in a daylight scene, there are enough of them to
/// cover the screen more than once, which takes 0.18 ms at 1440p on an Apple M5.
const VISIBLE_DISC_BRIGHTNESS: vec2<f32> = vec2(0.01, 0.03);

/// Pixels of a light are merged into one disc if their centers and blur radii are within this
/// fraction of the blur radius. Compared to one disc per pixel, this increases the error of half
/// resolution at night by 3%, and draws less than a third of the discs in a scene with a hundred
/// lights at 1440p. Without a limit, the error increases by 10%.
const MAX_MERGE_DISTANCE: f32 = 0.2;

const TILE_PIXELS: u32 = u32(constants::TILE_SIZE * constants::TILE_SIZE);

struct LightPixel {
    color: vec3<f32>,
    /// 0.0 if the pixel isn't part of a light. Stored, because `brightest_neighbor` could otherwise
    /// result in a cycle if the precision of the calculation varies.
    brightness: f32,
    /// Relative to the tile, because the squares below would be imprecise otherwise.
    center: vec2<f32>,
    /// The mean squared distance of the light around the pixel to the corner of the tile.
    squared_distance: f32,
    blur_radius: f32,
}

struct LightSums {
    color: vec3<f32>,
    /// The blur radius, center and squared distance, weighted by brightness.
    weighted: vec4<f32>,
}

var<workgroup> light_pixels: atomic<u32>;
var<workgroup> pixels: array<LightPixel, TILE_PIXELS>;
/// The brightest neighbor of each pixel. `merge_pixels` replaces it with the pixel whose disc it is
/// merged into.
var<workgroup> peaks: array<u32, TILE_PIXELS>;
var<workgroup> sums: array<LightSums, TILE_PIXELS>;

/// The center and squared distance of the light around a pixel. This includes pixels of other
/// tiles. Otherwise, the discs of a light on the edge of a tile are offset from each other, and
/// their edges are visible as rings.
fn light_extent(pixel: vec2<i32>, size: vec2<i32>, around: vec3<f32>) -> vec3<f32> {
    var sum = vec4(0.0);
    for (var i = 0; i < 9; i++) {
        let offset = vec2(i % 3, i / 3) - 1;
        let s = textureLoad(downsampled_image, clamp(pixel + offset, vec2(0), size - 1), 0);
        let weight = luminance(max(s.rgb - around, vec3(0.0)));
        let at = vec2<f32>(pixel % constants::TILE_SIZE + offset) + 0.5;
        sum += vec4(at, dot(at, at), 1.0) * weight;
    }
    return sum.xyz / sum.w;
}

fn brightest_neighbor(index: u32) -> u32 {
    let pixel = vec2(i32(index) % constants::TILE_SIZE, i32(index) / constants::TILE_SIZE);
    var brightest = index;
    for (var i = 0; i < 9; i++) {
        let neighbor = pixel + vec2(i % 3, i / 3) - 1;
        if any(neighbor < vec2(0)) || any(neighbor >= vec2(constants::TILE_SIZE)) {
            continue;
        }
        let other = u32(neighbor.y * constants::TILE_SIZE + neighbor.x);
        let brightness = pixels[other].brightness;
        let largest = pixels[brightest].brightness;
        // Without comparing indices, equally bright pixels would each be a peak.
        if brightness > largest || (brightness == largest && other > brightest) {
            brightest = other;
        }
    }
    return brightest;
}

fn merge_pixels() {
    for (var i = 0u; i < TILE_PIXELS; i++) {
        let pixel = pixels[i];
        if pixel.brightness == 0.0 {
            continue;
        }
        var peak = i;
        while peaks[peak] != peak {
            peak = peaks[peak];
        }
        let other = pixels[peak];
        let difference = vec3(pixel.center - other.center, pixel.blur_radius - other.blur_radius);
        if length(difference) > MAX_MERGE_DISTANCE * abs(pixel.blur_radius) {
            peak = i;
        }
        peaks[i] = peak;
        sums[peak].color += pixel.color;
        sums[peak].weighted += vec4(pixel.blur_radius, pixel.center, pixel.squared_distance)
            * pixel.brightness;
    }
}

fn store_lights(tile_start: vec2<i32>) {
    for (var i = 0u; i < TILE_PIXELS; i++) {
        let color = sums[i].color;
        if all(color == vec3(0.0)) {
            continue;
        }
        let index = atomicAdd(&draw_arguments.instance_count, 1u);
        if index >= arrayLength(&lights) {
            atomicSub(&draw_arguments.instance_count, 1u);
            return;
        }
        let mean = sums[i].weighted / luminance(color);
        let variance = max(mean.w - dot(mean.yz, mean.yz), 0.0);
        // The variance of a uniform square, summed over both axes, is a sixth of its squared width.
        // Adding the variance of the pixels themselves increases the error at night by 48%.
        let width = max(sqrt(6.0 * variance), 1.0);
        lights[index] = Light(color, mean.x, vec2<f32>(tile_start) + mean.yz, width);
        pixels[i].brightness = 0.0;
    }
}

@compute @workgroup_size(constants::TILE_SIZE, constants::TILE_SIZE, 1)
fn find_lights(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    // Bevy doesn't initialize workgroup memory by default.
    if index == 0u {
        atomicStore(&light_pixels, 0u);
    }
    workgroupBarrier();
    let size = vec2<i32>(textureDimensions(downsampled_image));
    let pixel = vec2<i32>(id.xy);
    let is_inside = all(pixel < size);
    let center = textureLoad(downsampled_image, min(pixel, size - 1), 0);
    var light = vec3(0.0);
    var extent = vec3(0.0);
    // This starts below `min_layer_radius`, because lights that remain in the downsampled image are
    // upsampled into visible squares.
    if is_inside && abs(center.a) * f32(settings.downsampling) > MIN_FULL_SIZE_RADIUS {
        // At least 3 pixels, to stay outside of the light itself.
        let ring_radius = max(abs(center.a), 3.0);
        var sum = vec4(0.0);
        // With 4 samples, lights flicker 6% more.
        for (var i = 0; i < 8; i++) {
            let angle = f32(i) * PI / 4.0;
            let offset = vec2<i32>(round(vec2(cos(angle), sin(angle)) * ring_radius));
            let s = textureLoad(downsampled_image, clamp(pixel + offset, vec2(0), size - 1), 0);
            let bright = luminance(s.rgb);
            // Other lights on the ring would hide this one.
            sum += vec4(s.rgb, 1.0) / (1.0 + bright * bright);
        }
        let around = sum.rgb / sum.a;
        let excess = max(center.rgb - around, vec3(0.0));
        let contrast = luminance(excess) / max(luminance(around), MIN_BRIGHTNESS);
        var share = smoothstep(LIGHT_CONTRAST.x, LIGHT_CONTRAST.y, contrast);
        let disc_brightness = luminance(excess) * share / (PI * center.a * center.a);
        share *= smoothstep(VISIBLE_DISC_BRIGHTNESS.x, VISIBLE_DISC_BRIGHTNESS.y, disc_brightness);
        if share > 0.0 {
            light = excess * share;
            atomicAdd(&light_pixels, 1u);
            extent = light_extent(pixel, size, around);
        }
    }
    var kept = center.rgb;
    // Most tiles have no lights.
    if workgroupUniformLoad(&light_pixels) > 0u {
        pixels[index] = LightPixel(light, luminance(light), extent.xy, extent.z, center.a);
        sums[index] = LightSums(vec3(0.0), vec4(0.0));
        workgroupBarrier();
        peaks[index] = brightest_neighbor(index);
        workgroupBarrier();
        if index == 0u {
            merge_pixels();
            store_lights(pixel);
        }
        workgroupBarrier();
        // Lights that don't fit into the buffer remain in the image.
        if pixels[peaks[index]].brightness == 0.0 {
            kept -= light;
        }
    }
    if is_inside {
        textureStore(image_without_lights, pixel, vec4(kept, center.a));
    }
}
