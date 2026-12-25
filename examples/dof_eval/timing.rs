//! Every 120 frames, logs the time that depth of field took on the GPU as percentiles, this crate's or
//! Bevy's. The first 120 are left out, as the GPU's clock speed is still settling.
//!
//! The time is between the ends of two one-texel render passes, just before and just after, each
//! reading the image the effect reads or writes, so that they wait for it. Metal has no timestamps
//! inside encoders, and stamps of its compute and render passes don't share a timeline.
//!
//! Bevy's pass is private, so its stamps can only be placed around bloom, depth of field and
//! tonemapping together. The camera has `Tonemapping::None` and no bloom, so that nothing else runs
//! between them.

use crate::{CONFIG, Frame, Impl, WARM_UP};
use bevy::{
    anti_alias::taa::temporal_anti_alias,
    core_pipeline::{
        schedule::{Core3d, Core3dSystems},
        tonemapping::tonemapping,
    },
    post_process::bloom::bloom,
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        extract_resource::ExtractResourcePlugin,
        render_resource::WgpuFeatures,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::ViewTarget,
    },
};
use bevy_dof::depth_of_field;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering},
};

const MARKER: &str = "
@group(0) @binding(0) var image: texture_2d<f32>;
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fragment() -> @location(0) vec4<f32> {
    return textureLoad(image, vec2<i32>(0, 0), 0);
}
";

/// Frames whose stamps aren't read yet. Without a window, the CPU can get dozens of frames ahead of the
/// GPU, and a frame without a free slot isn't timed.
const RING: usize = 128;
const FREE: u8 = 0;
/// Stamped this frame.
const STAMPED: u8 = 1;
/// Submitted, but the GPU may not have written the stamps yet.
const SUBMITTED: u8 = 2;
/// The GPU is done with the frame, so its stamps can be resolved.
const DONE: u8 = 3;
const MAPPING: u8 = 4;
const MAPPED: u8 = 5;
const FAILED: u8 = 6;

struct Slot {
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
}

#[derive(Resource)]
struct Timing {
    device: wgpu::Device,
    marker: wgpu::RenderPipeline,
    marker_target: wgpu::TextureView,
    /// Two for each slot, in one set, as Metal has room for few sets.
    queries: wgpu::QuerySet,
    slots: Vec<Slot>,
    period_ns: f32,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// This frame's slot.
    slot: usize,
    /// Each frame's time so far, in milliseconds.
    times: Vec<f64>,
    /// Whether the first frames, before the GPU settled at its clock speed, were left out.
    settled: bool,
}

/// How many frames each line of the log is of.
const FRAMES: usize = 120;

pub fn plugin(app: &mut App) {
    app.add_plugins(ExtractResourcePlugin::<Frame>::default());
    let render_app = app.sub_app_mut(RenderApp);
    render_app
        .add_systems(RenderStartup, init)
        .add_systems(Render, read_back.in_set(RenderSystems::Cleanup));
    if CONFIG.implementation == Impl::New {
        render_app.add_systems(
            Core3d,
            (
                stamp::<0>.before(depth_of_field),
                stamp::<1>.after(depth_of_field).before(temporal_anti_alias),
            )
                .in_set(Core3dSystems::EarlyPostProcess),
        );
    } else {
        render_app.add_systems(
            Core3d,
            (stamp::<0>.before(bloom), stamp::<1>.after(tonemapping))
                .in_set(Core3dSystems::PostProcess),
        );
    }
}

fn init(mut commands: Commands, device: Res<RenderDevice>, queue: Res<RenderQueue>) {
    if !device.features().contains(WgpuFeatures::TIMESTAMP_QUERY) {
        error!("The GPU has no timestamp queries, so depth of field can't be timed.");
        std::process::exit(1);
    }
    let device = device.wgpu_device();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("dof_timing_marker"),
        source: wgpu::ShaderSource::Wgsl(MARKER.into()),
    });
    let format = wgpu::TextureFormat::Rgba16Float;
    let marker = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("dof_timing_marker"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vertex"),
            compilation_options: default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fragment"),
            compilation_options: default(),
            targets: &[Some(format.into())],
        }),
        primitive: default(),
        depth_stencil: None,
        multisample: default(),
        multiview_mask: None,
        cache: None,
    });
    let marker_target = device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("dof_timing_marker"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&default());
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dof_timing"),
            size: 16,
            usage,
            mapped_at_creation: false,
        })
    };
    commands.insert_resource(Timing {
        marker,
        marker_target,
        queries: device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("dof_timing"),
            ty: wgpu::QueryType::Timestamp,
            count: 2 * RING as u32,
        }),
        slots: (0..RING)
            .map(|_| Slot {
                resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
                readback: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
                state: default(),
            })
            .collect(),
        period_ns: queue.get_timestamp_period(),
        device: device.clone(),
        state: default(),
    });
}

/// Writes timestamp `INDEX` once everything before it that the view's image depends on is done.
fn stamp<const INDEX: u32>(
    view: ViewQuery<&ViewTarget>,
    timing: Res<Timing>,
    frame: Res<Frame>,
    mut ctx: RenderContext,
) {
    // Still loading.
    if frame.0 <= -WARM_UP {
        return;
    }
    let index = timing.state.lock().unwrap().slot;
    let slot = &timing.slots[index];
    let expected = if INDEX == 0 { FREE } else { STAMPED };
    if slot.state.load(Ordering::Acquire) != expected {
        return;
    }
    slot.state.store(STAMPED, Ordering::Release);
    let image: &wgpu::TextureView = view.into_inner().main_texture_view();
    let group = timing.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dof_timing_marker"),
        layout: &timing.marker.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(image),
        }],
    });
    let encoder = ctx.command_encoder();
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("dof_timing_marker"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &timing.marker_target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
            query_set: &timing.queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(2 * index as u32 + INDEX),
        }),
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&timing.marker);
    pass.set_bind_group(0, &group, &[]);
    pass.draw(0..3, 0..1);
}

/// Reads the slots that are mapped, and resolves those of frames the GPU is done with. Resolving any
/// earlier, even in a later submission, can read a stamp before it is written: on Metal, that gave
/// the slot's previous one.
fn read_back(timing: Res<Timing>, queue: Res<RenderQueue>) {
    let mut state = timing.state.lock().unwrap();
    let slot = &timing.slots[state.slot];
    if slot.state.load(Ordering::Acquire) == STAMPED {
        slot.state.store(SUBMITTED, Ordering::Release);
        let done = slot.state.clone();
        queue.on_submitted_work_done(move || done.store(DONE, Ordering::Release));
    }
    for (index, slot) in timing.slots.iter().enumerate() {
        if slot.state.load(Ordering::Acquire) != DONE {
            continue;
        }
        let first = 2 * index as u32;
        let mut encoder = timing.device.create_command_encoder(&default());
        encoder.resolve_query_set(&timing.queries, first..first + 2, &slot.resolve, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, 16);
        queue.submit([encoder.finish()]);
        slot.state.store(MAPPING, Ordering::Release);
        let done = slot.state.clone();
        slot.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                done.store(
                    if result.is_ok() { MAPPED } else { FAILED },
                    Ordering::Release,
                );
            });
    }
    state.slot = (state.slot + 1) % RING;
    for slot in &timing.slots {
        match slot.state.load(Ordering::Acquire) {
            MAPPED => {
                if let Ok(bytes) = slot.readback.slice(..).get_mapped_range() {
                    let at = |i: usize| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
                    let ms = at(8).wrapping_sub(at(0)) as f64 * timing.period_ns as f64 * 1e-6;
                    // Clocks can jump.
                    if ms > 0.0 && ms < 1000.0 {
                        state.times.push(ms);
                    }
                }
            }
            FAILED => {}
            _ => continue,
        }
        slot.readback.unmap();
        slot.state.store(FREE, Ordering::Release);
    }
    if state.times.len() >= FRAMES {
        let mut times = std::mem::take(&mut state.times);
        if !state.settled {
            state.settled = true;
            return;
        }
        times.sort_by(f64::total_cmp);
        let at = |percent: usize| times[(times.len() - 1) * percent / 100];
        info!(
            "depth of field timing, {:?}, GPU ms over {} frames: \
             min {:.3}, p10 {:.3}, median {:.3}, p90 {:.3}, max {:.3}",
            CONFIG.implementation,
            times.len(),
            at(0),
            at(10),
            at(50),
            at(90),
            at(100)
        );
    }
}
