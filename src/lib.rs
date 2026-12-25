//! Depth of field for Bevy, as a standalone plugin: a half resolution gather that keeps what is
//! nearer than the focus apart from the rest, as current game engines do.
//!
//! Add [`DepthOfFieldPlugin`] to the app, and the [`DepthOfField`] component to a camera, instead
//! of Bevy's own component of the same name. The shader, `depth_of_field.wesl`, describes each
//! pass.

mod pipeline;
#[cfg(feature = "timing")]
mod timing;

use bevy::{
    camera::{PhysicalCameraParameters, Projection, TonemappingPass},
    core_pipeline::{
        prepass::{MotionVectorPrepass, ViewPrepassTextures},
        schedule::{Core3d, Core3dSystems},
    },
    diagnostic::FrameCount,
    ecs::{query::QueryItem, system::lifetimeless::Read},
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        diagnostic::RecordDiagnostics,
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
            UniformComponentPlugin,
        },
        render_resource::{
            BindGroupEntries, Buffer, BufferDescriptor, BufferInitDescriptor, BufferUsages,
            ComputePassDescriptor, Extent3d, LoadOp, Operations, PipelineCache,
            RenderPassColorAttachment, RenderPassDescriptor, ShaderType, StoreOp,
            TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        sync_component::SyncComponent,
        texture::{CachedTexture, TextureCache},
        view::{ViewDepthStencilTexture, ViewTarget, prepare_view_targets},
    },
};
use pipeline::{DepthOfFieldPipeline, DepthOfFieldPipelines};

/// Pixels of the half size image along each side of a tile. Must match `TILE` in the shader.
const TILE_SIZE: u32 = 8;
/// The format of the textures between the passes.
const FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// The format of how much of the background is guessed.
const GUESSED_FORMAT: TextureFormat = TextureFormat::R8Unorm;

/// Blurs what a camera isn't focused on, like a lens does.
///
/// ```
/// # use bevy::prelude::*;
/// # use bevy_dof::DepthOfField;
/// # fn setup(mut commands: Commands) {
/// commands.spawn((
///     Camera3d::default(),
///     DepthOfField {
///         focal_distance: 4.0,
///         aperture_f_stops: 1.4,
///         ..default()
///     },
/// ));
/// # }
/// ```
///
/// The amount of blur follows from the focal distance, f-number, sensor height and field of view,
/// and matches Bevy's own depth of field with the same settings.
///
/// It runs before temporal antialiasing, motion blur and bloom.
///
/// Limitations:
/// - What a blurred thing in the foreground hides isn't in the image, so the background seen
///   through its soft edges is a guess from what is around it.
/// - Transparent things aren't in the depth buffer, so they blur like what is behind them.
/// - Custom projections aren't supported: they get no blur.
/// - It needs compute shaders, so it does nothing on WebGL2.
#[derive(Component, Reflect, Clone, Copy, Debug)]
#[reflect(Component, Default, Clone)]
#[require(TonemappingPass)]
pub struct DepthOfField {
    /// The distance to what is in focus, in meters.
    pub focal_distance: f32,
    /// The f-number: the lens's focal length divided by its aperture's diameter. Lower blurs more.
    pub aperture_f_stops: f32,
    /// The height of the camera's sensor, in meters. With the field of view, it gives the lens's
    /// focal length. The default is Bevy's: 18.66 mm, for Super 35 film.
    pub sensor_height: f32,
    /// Things further than this blur as if they were at this distance.
    pub max_depth: f32,
    /// The largest blur radius, as a fraction of the view's width. Things further out of focus than
    /// this aren't blurred more. Larger blurs are noisier, as the same samples are spread wider.
    pub max_blur: f32,
    /// How many points of the aperture each blurred pixel is averaged from. Zero turns the effect
    /// off.
    pub samples: u32,
    /// How many blades close the aperture, which gives small lights out of focus their shape. Fewer
    /// than 3 is a circle.
    pub blades: u32,
    /// How far the blades bow out, from `0.0` for a polygon to `1.0` for a circle.
    pub roundness: f32,
    /// The aperture's rotation, in radians, counterclockwise.
    pub rotation: f32,
}

impl Default for DepthOfField {
    fn default() -> Self {
        Self::from_physical_camera(&PhysicalCameraParameters::default())
    }
}

impl DepthOfField {
    /// The depth of field of a physical camera. With the same parameters given to
    /// [`Exposure::from_physical_camera`](bevy::camera::Exposure::from_physical_camera), blur and
    /// exposure match.
    pub fn from_physical_camera(camera: &PhysicalCameraParameters) -> Self {
        Self {
            focal_distance: 10.0,
            aperture_f_stops: camera.aperture_f_stops,
            sensor_height: camera.sensor_height,
            max_depth: f32::INFINITY,
            max_blur: 0.025,
            samples: 48,
            blades: 0,
            roundness: 0.0,
            rotation: 0.0,
        }
    }
}

/// [`DepthOfField`] on the GPU. See `DepthOfField` in the shader.
#[doc(hidden)]
#[derive(Component, ShaderType, Clone, Copy)]
pub struct DepthOfFieldUniform {
    depth_from_view: Vec4,
    focal_distance: f32,
    blur_scale: f32,
    max_depth: f32,
    max_blur: f32,
    samples: u32,
    blades: u32,
    roundness: f32,
    rotation: f32,
}

impl DepthOfFieldUniform {
    fn new(settings: &DepthOfField, projection: &Projection) -> Option<Self> {
        // The height of the view at the focal distance.
        let view_height = match projection {
            Projection::Perspective(p) => 2.0 * settings.focal_distance * (0.5 * p.fov).tan(),
            Projection::Orthographic(o) => o.area.height(),
            Projection::Custom(_) => return None,
        };
        if settings.samples == 0 {
            return None;
        }
        let sensor = settings.sensor_height;
        let clip_from_view = projection.get_clip_from_view();
        Some(Self {
            depth_from_view: Vec4::new(
                clip_from_view.z_axis.z,
                clip_from_view.w_axis.z,
                clip_from_view.z_axis.w,
                clip_from_view.w_axis.w,
            ),
            focal_distance: settings.focal_distance,
            // As in Bevy's, kept finite when focused within the focal length.
            blur_scale: sensor
                / (settings.aperture_f_stops * view_height * (view_height - sensor))
                    .max(f32::EPSILON),
            // The shader can't be given infinity on every platform.
            max_depth: settings.max_depth.min(1e9),
            max_blur: settings.max_blur.max(0.0),
            samples: settings.samples,
            blades: settings.blades,
            roundness: settings.roundness.clamp(0.0, 1.0),
            rotation: settings.rotation,
        })
    }
}

impl SyncComponent<RenderApp> for DepthOfField {
    type Target = (
        DepthOfFieldUniform,
        DepthOfFieldPipelines,
        DepthOfFieldTextures,
        DepthOfFieldLights,
    );
}

impl ExtractComponent<RenderApp> for DepthOfField {
    type QueryData = (Read<Self>, Read<Projection>);
    type QueryFilter = With<Camera>;
    type Out = DepthOfFieldUniform;

    fn extract_component((settings, projection): QueryItem<Self::QueryData>) -> Option<Self::Out> {
        DepthOfFieldUniform::new(settings, projection)
    }
}

/// The most half size pixels drawn as lights. Each is 32 bytes.
const MOST_LIGHTS: u64 = 32768;

/// The small bright things that `find_lights` in the shader found, and the arguments to draw them.
#[doc(hidden)]
#[derive(Component)]
pub struct DepthOfFieldLights {
    lights: Buffer,
    draw_arguments: Buffer,
}

struct Steadied {
    /// The half size image, averaged over the last frames, but for lasting lights.
    image: CachedTexture,
    /// The average up to this frame, and up to the last one. See `history` in the shader.
    history: [CachedTexture; 2],
}

/// The textures between the passes.
#[doc(hidden)]
#[derive(Component)]
pub struct DepthOfFieldTextures {
    half_image: CachedTexture,
    /// Only with motion vectors, and without MSAA.
    steadied: Option<Steadied>,
    /// Without the lights that are drawn separately.
    without_lights: CachedTexture,
    tiles: CachedTexture,
    dilated_tiles: CachedTexture,
    /// The background, the foreground and how much is guessed, from the gather, and again once
    /// smoothed. See `Layers` in the shader.
    layers: [CachedTexture; 3],
    smoothed: [CachedTexture; 3],
    half_size: UVec2,
}

/// Adds [`DepthOfField`] to the app.
#[derive(Default)]
pub struct DepthOfFieldPlugin;

impl Plugin for DepthOfFieldPlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::embedded_asset!(app, "depth_of_field.wesl");
        app.add_plugins((
            ExtractComponentPlugin::<DepthOfField>::default(),
            UniformComponentPlugin::<DepthOfFieldUniform>::default(),
        ));
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(RenderStartup, pipeline::init_pipeline)
            .add_systems(
                Render,
                (
                    pipeline::prepare_pipelines.in_set(RenderSystems::Prepare),
                    (make_depth_readable, prepare_textures, prepare_lights)
                        .after(prepare_view_targets)
                        .in_set(RenderSystems::PrepareViews)
                        .ambiguous_with_all(),
                ),
            )
            // Temporal antialiasing makes small bright things flicker, which would show in the whole
            // disc each blurs into. Its depth is also of this frame, unlike the image after it.
            // Motion blur and bloom are in the next set, `PostProcess`: things blur by their
            // motion while the shutter is open, however sharp the lens made them.
            .add_systems(
                Core3d,
                depth_of_field
                    .before(bevy::anti_alias::taa::temporal_anti_alias)
                    .in_set(Core3dSystems::EarlyPostProcess),
            );
        #[cfg(feature = "timing")]
        timing::install(render_app);
    }
}

fn make_depth_readable(mut cameras: Query<&mut Camera3d, With<DepthOfFieldUniform>>) {
    for mut camera in &mut cameras {
        camera.depth_texture_usages.0 |= TextureUsages::TEXTURE_BINDING.bits();
    }
}

fn prepare_textures(
    mut commands: Commands,
    device: Res<RenderDevice>,
    mut cache: ResMut<TextureCache>,
    frames: Res<FrameCount>,
    views: Query<(Entity, &ViewTarget, &Msaa, Has<MotionVectorPrepass>), With<DepthOfFieldUniform>>,
) {
    for (entity, target, msaa, has_motion) in &views {
        let size = target.main_texture().size();
        let half_size = UVec2::new(size.width.div_ceil(2), size.height.div_ceil(2));
        let mut texture = |label, format, size: UVec2, usage| {
            cache.get(
                &device,
                TextureDescriptor {
                    label: Some(label),
                    size: Extent3d {
                        width: size.x,
                        height: size.y,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: usage | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let tiles = half_size.map(|n| n.div_ceil(TILE_SIZE));
        let (written, drawn) = (
            TextureUsages::STORAGE_BINDING,
            TextureUsages::RENDER_ATTACHMENT,
        );
        let steadied = (has_motion && *msaa == Msaa::Off).then(|| {
            let mut history = ["dof_history_1", "dof_history_2"]
                .map(|label| texture(label, FORMAT, half_size, written));
            if frames.0 % 2 == 1 {
                history.reverse();
            }
            Steadied {
                image: texture("dof_steadied", FORMAT, half_size, written),
                history,
            }
        });
        commands.entity(entity).insert(DepthOfFieldTextures {
            steadied,
            half_image: texture("dof_half_image", FORMAT, half_size, written),
            without_lights: texture("dof_without_lights", FORMAT, half_size, written),
            tiles: texture("dof_tiles", FORMAT, tiles, written),
            dilated_tiles: texture("dof_dilated_tiles", FORMAT, tiles, written),
            layers: [
                texture("dof_background", FORMAT, half_size, drawn),
                texture("dof_foreground", FORMAT, half_size, drawn),
                texture("dof_guessed", GUESSED_FORMAT, half_size, drawn),
            ],
            smoothed: [
                texture("dof_smoothed_background", FORMAT, half_size, drawn),
                texture("dof_smoothed_foreground", FORMAT, half_size, drawn),
                texture("dof_smoothed_guessed", GUESSED_FORMAT, half_size, drawn),
            ],
            half_size,
        });
    }
}

fn prepare_lights(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    views: Query<(Entity, Option<&DepthOfFieldLights>), With<DepthOfFieldUniform>>,
) {
    for (entity, lights) in &views {
        // Four corners each, and none found yet.
        let nothing = [4u32, 0, 0, 0];
        let nothing: &[u8] = &nothing.map(u32::to_ne_bytes).concat();
        if let Some(lights) = lights {
            queue.write_buffer(&lights.draw_arguments, 0, nothing);
            continue;
        }
        commands.entity(entity).insert(DepthOfFieldLights {
            lights: device.create_buffer(&BufferDescriptor {
                label: Some("dof_lights"),
                size: MOST_LIGHTS * 32,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            draw_arguments: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("dof_draw_arguments"),
                contents: nothing,
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            }),
        });
    }
}

fn drawn_to(view: &TextureView) -> Option<RenderPassColorAttachment<'_>> {
    Some(RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: Operations {
            load: LoadOp::Clear(default()),
            store: StoreOp::Store,
        },
    })
}

/// Draws the depth of field of one view.
#[allow(clippy::type_complexity)]
pub fn depth_of_field(
    view: ViewQuery<(
        &ViewTarget,
        &ViewDepthStencilTexture,
        &DepthOfFieldPipelines,
        &DepthOfFieldTextures,
        &DepthOfFieldLights,
        &DynamicUniformIndex<DepthOfFieldUniform>,
        Option<&ViewPrepassTextures>,
    )>,
    pipeline: Res<DepthOfFieldPipeline>,
    pipeline_cache: Res<PipelineCache>,
    uniforms: Res<ComponentUniforms<DepthOfFieldUniform>>,
    mut ctx: RenderContext,
) {
    let (target, depth, pipelines, textures, lights, uniform_index, prepass) = view.into_inner();
    let (
        Some(depth),
        Some(settings),
        Some(prepare),
        Some(dilate),
        Some(find_lights),
        Some(gather),
        Some(smooth),
        Some(draw_lights),
        Some(composite),
    ) = (
        depth.attachment.depth_stencil_views().depth_only_view(),
        uniforms.uniforms().binding(),
        pipeline_cache.get_compute_pipeline(pipelines.prepare),
        pipeline_cache.get_compute_pipeline(pipelines.dilate),
        pipeline_cache.get_compute_pipeline(pipelines.find_lights),
        pipeline_cache.get_render_pipeline(pipelines.gather),
        pipeline_cache.get_render_pipeline(pipelines.smooth),
        pipeline_cache.get_render_pipeline(pipelines.draw_lights),
        pipeline_cache.get_render_pipeline(pipelines.composite),
    )
    else {
        return;
    };
    let device = ctx.render_device().clone();
    let offset = [uniform_index.index()];
    let post_process = target.post_process_write();
    let source = post_process.source;
    let half_image = &textures.half_image.default_view;
    // Until its pipeline is ready, do without.
    let steady = textures.steadied.as_ref().and_then(|steadied| {
        let motion = prepass?.motion_vectors_view()?;
        let pipeline = pipeline_cache.get_compute_pipeline(pipelines.steady?)?;
        let [now, last] = steadied.history.each_ref().map(|t| &t.default_view);
        Some((pipeline, &steadied.image.default_view, now, last, motion))
    });
    let steadied = steady.map_or(half_image, |(_, image, ..)| image);
    let without_lights = &textures.without_lights.default_view;
    let tiles = &textures.tiles.default_view;
    let dilated = &textures.dilated_tiles.default_view;
    let [background, foreground, guessed] = textures.layers.each_ref().map(|t| &t.default_view);
    let [smooth_background, smooth_foreground, smooth_guessed] =
        textures.smoothed.each_ref().map(|t| &t.default_view);
    let layout = |layout| pipeline_cache.get_bind_group_layout(layout);

    let prepare_group = device.create_bind_group(
        "dof_prepare",
        &layout(pipeline.prepare_layout(pipelines.multisampled)),
        &BindGroupEntries::with_indices((
            (0, settings.clone()),
            (1, source),
            (2, depth),
            (8, half_image),
            (9, tiles),
        )),
    );
    let dilate_group = device.create_bind_group(
        "dof_dilate",
        &layout(&pipeline.dilate_layout),
        &BindGroupEntries::with_indices((
            (0, settings.clone()),
            (1, source),
            (4, tiles),
            (9, dilated),
        )),
    );
    let gather_group = device.create_bind_group(
        "dof_gather",
        &layout(&pipeline.gather_layout),
        &BindGroupEntries::with_indices(((0, settings.clone()), (3, without_lights), (4, dilated))),
    );
    let steady = steady.map(|(steady, image, now, last, motion)| {
        let group = device.create_bind_group(
            "dof_steady",
            &layout(&pipeline.steady_layout),
            &BindGroupEntries::with_indices((
                (0, settings.clone()),
                (2, depth),
                (3, half_image),
                (7, &pipeline.linear_sampler),
                (8, image),
                (14, last),
                (15, motion),
                (16, now),
            )),
        );
        (steady, group)
    });
    let find_lights_group = device.create_bind_group(
        "dof_find_lights",
        &layout(&pipeline.find_lights_layout),
        &BindGroupEntries::with_indices((
            (0, settings.clone()),
            (3, steadied),
            (8, without_lights),
            (11, lights.lights.as_entire_binding()),
            (12, lights.draw_arguments.as_entire_binding()),
        )),
    );
    let draw_lights_group = device.create_bind_group(
        "dof_draw_lights",
        &layout(&pipeline.draw_lights_layout),
        &BindGroupEntries::with_indices((
            (0, settings.clone()),
            (3, half_image),
            (13, lights.lights.as_entire_binding()),
        )),
    );
    let smooth_group = device.create_bind_group(
        "dof_smooth",
        &layout(&pipeline.smooth_layout),
        &BindGroupEntries::with_indices((
            (4, dilated),
            (5, background),
            (6, foreground),
            (10, guessed),
        )),
    );
    let composite_group = device.create_bind_group(
        "dof_composite",
        &layout(pipeline.composite_layout(pipelines.multisampled)),
        &BindGroupEntries::with_indices((
            (0, settings),
            (1, source),
            (2, depth),
            (4, dilated),
            (5, smooth_background),
            (6, smooth_foreground),
            (7, &pipeline.linear_sampler),
            (10, smooth_guessed),
        )),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "depth_of_field");
    {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("dof_prepare"),
                timestamp_writes: None,
            });
        let groups = textures.half_size.map(|n| n.div_ceil(TILE_SIZE));
        pass.set_pipeline(prepare);
        pass.set_bind_group(0, &prepare_group, &offset);
        pass.dispatch_workgroups(groups.x, groups.y, 1);
        pass.set_pipeline(dilate);
        pass.set_bind_group(0, &dilate_group, &offset);
        pass.dispatch_workgroups(groups.x.div_ceil(8), groups.y.div_ceil(8), 1);
        if let Some((steady, group)) = &steady {
            pass.set_pipeline(steady);
            pass.set_bind_group(0, group, &offset);
            pass.dispatch_workgroups(groups.x, groups.y, 1);
        }
        pass.set_pipeline(find_lights);
        pass.set_bind_group(0, &find_lights_group, &offset);
        pass.dispatch_workgroups(groups.x, groups.y, 1);
    }
    let layers = [
        drawn_to(background),
        drawn_to(foreground),
        drawn_to(guessed),
    ];
    let smoothed = [
        drawn_to(smooth_background),
        drawn_to(smooth_foreground),
        drawn_to(smooth_guessed),
    ];
    // Over what is there.
    let lit = [smooth_background, smooth_foreground].map(|view| {
        drawn_to(view).map(|mut attachment| {
            attachment.ops.load = LoadOp::Load;
            attachment
        })
    });
    let image = [drawn_to(post_process.destination)];
    for (label, pipeline, targets, group, offset) in [
        (
            "dof_gather",
            gather,
            &layers[..],
            &gather_group,
            &offset[..],
        ),
        ("dof_smooth", smooth, &smoothed[..], &smooth_group, &[]),
        (
            "dof_draw_lights",
            draw_lights,
            &lit[..],
            &draw_lights_group,
            &offset[..],
        ),
        (
            "dof_composite",
            composite,
            &image[..],
            &composite_group,
            &offset[..],
        ),
    ] {
        let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some(label),
            color_attachments: targets,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_render_pipeline(pipeline);
        pass.set_bind_group(0, group, offset);
        if label == "dof_draw_lights" {
            pass.draw_indirect(&lights.draw_arguments, 0);
        } else {
            pass.draw(0..3, 0..1);
        }
    }
    time_span.end(ctx.command_encoder());
}
