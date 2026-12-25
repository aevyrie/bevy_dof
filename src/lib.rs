//! Depth of field for Bevy, as a standalone plugin: a low resolution gather that keeps what is
//! nearer than the focus apart from the rest, as current game engines do.
//!
//! Add [`DepthOfFieldPlugin`] to the app, and the [`DepthOfField`] component to a camera, instead
//! of Bevy's own component of the same name.
//!
//! The technique is after Jimenez, "Next Generation Post Processing in Call of Duty: Advanced
//! Warfare" (SIGGRAPH 2014), and Abadie, "A Life of a Bokeh" (SIGGRAPH 2018). Its passes, each in
//! the shader of the same name:
//!
//! 1. `downsample` shrinks the image with each pixel's blur radius, and finds the
//!    largest radii in each tile.
//! 2. `dilate` finds the largest radii that reach each tile from the tiles around it.
//! 3. `temporal_filter` averages the image over the last frames, if there are motion vectors.
//! 4. `find_lights` takes small bright things out of the image.
//! 5. `gather` blurs the image into a background and a foreground layer.
//! 6. `smooth_layers` averages out the gather's noise.
//! 7. `composite` puts the layers together at full size, with what is in focus.
//! 8. `draw_lights` adds the small bright things, each as an image of the aperture.

mod node;
mod pipeline;
mod resources;
mod uniform;

pub use node::depth_of_field;

use bevy::{
    anti_alias::taa::temporal_anti_alias,
    asset::embedded_asset,
    camera::{PhysicalCameraParameters, TonemappingPass},
    core_pipeline::schedule::{Core3d, Core3dSystems},
    prelude::*,
    render::{
        GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems,
        extract_component::{ExtractComponentPlugin, UniformComponentPlugin},
        render_resource::{
            DownlevelFlags, SpecializedRenderPipelines, TextureFormat, TextureUsages,
        },
        renderer::{RenderAdapter, RenderDevice},
    },
    shader::load_shader_library,
};
use pipeline::DepthOfFieldPipelines;
use uniform::DepthOfFieldUniform;

/// Adds [`DepthOfField`] to the app.
#[derive(Default)]
pub struct DepthOfFieldPlugin;

/// Blurs what a [`Camera3d`] isn't focused on, like a lens does.
///
/// ```
/// # use bevy::{core_pipeline::prepass::MotionVectorPrepass, prelude::*};
/// # use bevy_dof::DepthOfField;
/// # fn setup(mut commands: Commands) {
/// commands.spawn((
///     Camera3d::default(),
///     DepthOfField {
///         focal_distance: 4.0,
///         aperture_f_stops: 1.4,
///         ..default()
///     },
///     // Optional: without these two, small bright things flicker.
///     MotionVectorPrepass,
///     Msaa::Off,
/// ));
/// # }
/// ```
///
/// The amount of blur follows from the focal distance, f-number, sensor height and field of view,
/// and matches Bevy's own depth of field with the same settings, up to the largest blur of each.
///
/// It runs before temporal antialiasing, motion blur and bloom.
///
/// # Usage notes
///
/// - Things smaller than a pixel that are there in one frame and gone in the next, such as glints,
///   flicker, each as a whole disc. With a [`MotionVectorPrepass`] and [`Msaa::Off`], both of which
///   [`TemporalAntiAliasing`] needs too, they are averaged over the last frames instead.
/// - What a blurred thing in the foreground hides isn't in the image, so the background seen through
///   its edge is guessed from what is around it.
/// - Transparent things blur like what is behind them.
/// - The image comes out opaque, so don't use it on a camera that is drawn over another's image.
/// - Cameras that share a render target, as for split screen, also need [`Hdr`]. Without it their image
///   is tonemapped before this blurs it, and bright things lose their discs.
/// - Custom projections get no blur, and DLSS isn't supported. A [`sub_camera_view`] or an oblique
///   [`near_clip_plane`] makes the amount of blur wrong.
/// - It needs compute shaders. Without them, as on WebGL2, the plugin logs a warning and does
///   nothing.
///
/// [`Hdr`]: bevy::camera::Hdr
/// [`sub_camera_view`]: Camera::sub_camera_view
/// [`near_clip_plane`]: PerspectiveProjection::near_clip_plane
/// [`MotionVectorPrepass`]: bevy::core_pipeline::prepass::MotionVectorPrepass
/// [`TemporalAntiAliasing`]: bevy::anti_alias::taa::TemporalAntiAliasing
#[derive(Component, Reflect, Clone, Copy, Debug)]
#[reflect(Component, Default, Clone, Debug)]
#[require(TonemappingPass)]
#[doc(alias = "Bokeh")]
pub struct DepthOfField {
    /// The distance from the camera to what is in focus, in meters, along the direction it looks. 10 by
    /// default.
    pub focal_distance: f32,
    /// The [f-number]. Lower blurs more. That of [`PhysicalCameraParameters`] by default.
    ///
    /// [f-number]: https://en.wikipedia.org/wiki/F-number
    pub aperture_f_stops: f32,
    /// The height of the [image sensor], in meters. That of a Super 35 sensor by default.
    ///
    /// A larger sensor has a longer lens for the same field of view, and so blurs more.
    ///
    /// No lens is orthographic. For such a camera, set this to half the height of its view in world
    /// units. The f-number is then the distance from the focus at which the blur is one world unit
    /// wide.
    ///
    /// [image sensor]: https://en.wikipedia.org/wiki/Image_sensor_format
    pub sensor_height: f32,
    /// Anything farther than this, in meters, is blurred as if it were at this distance. Infinity by
    /// default. Useful to limit the blur of the sky.
    pub max_depth: f32,
    /// The largest blur radius, as a fraction of the view's width. 0.025 by default, and 0.1 at most.
    /// Larger costs more, and has more noise. 0 turns the effect off.
    ///
    /// Bevy's `max_circle_of_confusion_diameter` is a diameter in pixels: twice this, times the
    /// width.
    pub max_blur: f32,
    /// Samples per pixel of the image that is blurred, for each of the background and the foreground.
    /// 32 by default, and 256 at most. More has less noise. 0 turns the effect off.
    pub samples: u32,
    /// Sides of the aperture, which out of focus lights take the shape of. 0 by default. Anything under
    /// 3 is a circle.
    pub blades: u32,
    /// How far the aperture's blades bow outward, from 0, the default, for straight sides, to 1 for a
    /// circle.
    pub roundness: f32,
    /// Turns the aperture, in radians, counterclockwise. At 0, the default, a corner points right in
    /// what is beyond the focus, and left in what is nearer.
    pub rotation: f32,
    /// Set to true to forget the last frames, such as when the camera cuts to another view.
    ///
    /// It is set back to false at the start of the next frame.
    pub reset: bool,
    /// The size of the image that is blurred. A quarter of the view's width and height by default.
    pub resolution: DepthOfFieldResolution,
}

/// The size of the image that [`DepthOfField`] blurs, next to the camera's.
#[derive(Reflect, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[reflect(Default, Clone, Debug, PartialEq)]
pub enum DepthOfFieldResolution {
    /// Half its width and height. Takes about 1.6 times as long, for finer detail in slight blurs.
    Half,
    /// A quarter of its width and height.
    #[default]
    Quarter,
}

impl DepthOfField {
    /// The lens of a physical camera, with its f-number and sensor size. All other fields have their
    /// default values.
    pub fn from_physical_camera(camera: &PhysicalCameraParameters) -> Self {
        Self {
            sensor_height: camera.sensor_height,
            aperture_f_stops: camera.aperture_f_stops,
            ..default()
        }
    }
}

impl Default for DepthOfField {
    fn default() -> Self {
        let camera = PhysicalCameraParameters::default();
        Self {
            focal_distance: 10.0,
            aperture_f_stops: camera.aperture_f_stops,
            sensor_height: camera.sensor_height,
            max_depth: f32::INFINITY,
            max_blur: 0.025,
            samples: 32,
            blades: 0,
            roundness: 0.0,
            rotation: 0.0,
            reset: false,
            resolution: DepthOfFieldResolution::default(),
        }
    }
}

impl Plugin for DepthOfFieldPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "layers.wesl");
        load_shader_library!(app, "light.wesl");
        load_shader_library!(app, "utils.wesl");
        embedded_asset!(app, "composite.wesl");
        embedded_asset!(app, "dilate.wesl");
        embedded_asset!(app, "downsample.wesl");
        embedded_asset!(app, "draw_lights.wesl");
        embedded_asset!(app, "find_lights.wesl");
        embedded_asset!(app, "gather.wesl");
        embedded_asset!(app, "coarse.wesl");
        embedded_asset!(app, "smooth_layers.wesl");
        embedded_asset!(app, "temporal_filter.wesl");
        app.add_plugins((
            ExtractComponentPlugin::<DepthOfField>::default(),
            UniformComponentPlugin::<DepthOfFieldUniform>::default(),
        ))
        .add_systems(First, finish_reset);
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        if let Some(missing) = missing_support(render_app.world()) {
            warn!("DepthOfFieldPlugin not loaded. GPU lacks support for {missing}.");
            return;
        }

        render_app
            .init_gpu_resource::<SpecializedRenderPipelines<DepthOfFieldPipelines>>()
            .add_systems(
                RenderStartup,
                (pipeline::init_pipelines, resources::remove_lost_resources),
            )
            .add_systems(
                Render,
                (
                    resources::configure_depth_usages
                        .in_set(RenderSystems::PrepareViews)
                        .ambiguous_with(RenderSystems::PrepareViews),
                    pipeline::prepare_composite_pipelines.in_set(RenderSystems::Prepare),
                    (
                        resources::prepare_textures,
                        resources::prepare_history.after(pipeline::prepare_composite_pipelines),
                        resources::prepare_lights,
                    )
                        .in_set(RenderSystems::PrepareResources),
                ),
            )
            // Temporal antialiasing makes small bright things flicker, which would show in the whole
            // disc each blurs into. Its depth is also of this frame, unlike the image after it.
            // Motion blur and bloom are in the next set, `PostProcess`: things blur by their
            // motion while the shutter is open, however sharp the lens made them.
            .add_systems(
                Core3d,
                depth_of_field
                    .before(temporal_anti_alias)
                    .in_set(Core3dSystems::EarlyPostProcess),
            );
    }
}

/// What the effect needs and the GPU doesn't have.
fn missing_support(render_world: &World) -> Option<&'static str> {
    let adapter = render_world.resource::<RenderAdapter>();
    let flags = adapter.get_downlevel_capabilities().flags;
    let storage_format = adapter
        .get_texture_format_features(TextureFormat::Rgba16Float)
        .allowed_usages
        .contains(TextureUsages::STORAGE_BINDING);
    // The device's limits, unlike the adapter's, take `WGPU_SETTINGS_PRIO` into account.
    let limits = render_world.resource::<RenderDevice>().limits();
    if !flags.contains(DownlevelFlags::COMPUTE_SHADERS) {
        Some("compute shaders")
    } else if !flags.contains(DownlevelFlags::INDIRECT_EXECUTION) {
        Some("indirect draws")
    } else if !flags.contains(DownlevelFlags::VERTEX_STORAGE) {
        Some("storage buffers in vertex shaders")
    } else if !storage_format || limits.max_storage_textures_per_shader_stage < 3 {
        Some("three storage textures, and TextureFormat::Rgba16Float for them")
    } else if limits.max_storage_buffers_per_shader_stage < 2 {
        Some("two storage buffers")
    } else {
        None
    }
}

/// Sets [`DepthOfField::reset`] back, once a frame was rendered with it.
fn finish_reset(mut cameras: Query<&mut DepthOfField>) {
    for mut settings in &mut cameras {
        if settings.reset {
            settings.reset = false;
        }
    }
}
