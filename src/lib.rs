//! Depth of field for Bevy, as a standalone plugin.
//!
//! Add [`DepthOfFieldPlugin`] to the app, and the [`DepthOfField`] component to a camera, instead
//! of Bevy's own component of the same name.
//!
//! The implementation is based on:
//!
//! - Jorge Jimenez, [Next Generation Post Processing in Call of Duty: Advanced Warfare][Jimenez14],
//!   SIGGRAPH 2014
//! - Guillaume Abadie, [A Life of a Bokeh][Abadie18], SIGGRAPH 2018
//! - Brian Karis, [High Quality Temporal Supersampling][Karis14], SIGGRAPH 2014
//!
//! [Jimenez14]: http://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare
//! [Abadie18]: https://advances.realtimerendering.com/s2018/
//! [Karis14]: https://advances.realtimerendering.com/s2014/#_HIGH-QUALITY_TEMPORAL_SUPERSAMPLING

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

/// A plugin that adds support for the [`DepthOfField`] effect.
#[derive(Default)]
pub struct DepthOfFieldPlugin;

/// A component that enables a depth of field postprocessing effect when attached to a [`Camera3d`],
/// simulating the focus of a camera lens.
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
///     // Optional, see the usage notes.
///     MotionVectorPrepass,
///     Msaa::Off,
/// ));
/// # }
/// ```
///
/// The amount of blur follows from the focal distance, f-number, sensor height and field of view,
/// and matches Bevy's own depth of field with the same settings, up to the largest blur of each.
///
/// This runs before temporal anti-aliasing, motion blur and bloom.
///
/// # Usage notes
///
/// - Subpixel highlights flicker, and blurring turns each of them into a flickering disc. To reduce
///   this, add a [`MotionVectorPrepass`] and [`Msaa::Off`], which [`TemporalAntiAliasing`] also
///   requires. The input of the effect is then accumulated over multiple frames.
/// - The background behind a blurry foreground object isn't in the image, so it is guessed from the
///   object's surroundings.
/// - Transparent objects don't write depth, so they are blurred like whatever is behind them.
/// - The output is opaque, so this can't be used on a camera that is composited over another one.
/// - Cameras that share a render target, for example for split screen, also need [`Hdr`]. Without
///   it, the image is tonemapped before it is blurred, which dims the bokeh of bright lights.
/// - Custom projections and DLSS aren't supported. The amount of blur is incorrect with a
///   [`sub_camera_view`] or an oblique [`near_clip_plane`].
/// - This requires compute shaders, indirect draws and storage buffers in vertex shaders. On
///   platforms without them, such as WebGL2, the plugin logs a warning and does nothing.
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
    /// The distance from the camera to what is in focus, in meters, along the direction it looks.
    /// 10 by default.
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
    /// Anything farther than this, in meters, is blurred as if it were at this distance. Infinity
    /// by default. Useful to limit the blur of the sky.
    pub max_depth: f32,
    /// The largest blur radius, as a fraction of the view's width. 0.025 by default, and 0.1 at
    /// most. Larger costs more, and has more noise. 0 turns the effect off.
    ///
    /// Bevy's `max_circle_of_confusion_diameter` is a diameter in pixels: twice this, times the
    /// width.
    pub max_blur: f32,
    /// The maximum number of samples per pixel of the downsampled image, for the background and the
    /// foreground each. Higher values are less noisy but slower.
    ///
    /// Defaults to 32, and is limited to 256. 0 turns the effect off.
    pub samples: u32,
    /// The number of blades of the aperture, which determines the shape of out-of-focus lights.
    ///
    /// Defaults to 0. Values below 3 are a circle.
    pub blades: u32,
    /// How curved the blades of the aperture are, from 0.0 for straight sides to 1.0 for a circle.
    ///
    /// Defaults to 0.0.
    pub roundness: f32,
    /// The counterclockwise rotation of the aperture, in radians.
    ///
    /// Defaults to 0.0, where a corner points to the right behind the focal plane, and to the left
    /// in front of it.
    pub rotation: f32,
    /// Set to true to discard the temporal history, for example after a camera cut.
    ///
    /// This is automatically set back to false at the start of the next frame.
    pub reset: bool,
    /// The resolution that the blur is calculated at.
    ///
    /// Defaults to [`DepthOfFieldResolution::Quarter`].
    pub resolution: DepthOfFieldResolution,
}

/// The resolution that [`DepthOfField`] calculates the blur at, relative to the camera's viewport.
#[derive(Reflect, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[reflect(Default, Clone, Debug, PartialEq)]
pub enum DepthOfFieldResolution {
    /// Half of the width and height. This has finer detail in slightly blurry areas, but is slower.
    Half,
    /// A quarter of the width and height.
    #[default]
    Quarter,
}

impl DepthOfField {
    /// The lens of a physical camera, with its f-number and sensor size. All other fields have
    /// their default values.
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
            // Matches Bevy's default of 64 pixels in diameter for a view that is 1280 pixels wide.
            max_blur: 0.025,
            // At a quarter of the resolution, 16 samples look the same. At half, they increase the
            // error compared to a reference by 4%, and 64 reduce it by less than 1%.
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
        embedded_asset!(app, "smooth_layers.wesl");
        embedded_asset!(app, "temporal_filter.wesl");
        app.add_plugins((
            ExtractComponentPlugin::<DepthOfField>::default(),
            UniformComponentPlugin::<DepthOfFieldUniform>::default(),
        ))
        .add_systems(First, clear_reset);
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
                (
                    pipeline::init_pipelines,
                    resources::remove_resources_of_lost_device,
                ),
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
            // This runs before TAA, because small lights flicker in its output when they move, and
            // blurring them would make entire discs flicker. Its output also doesn't match the
            // depth texture, which has the jitter of the current frame.
            .add_systems(
                Core3d,
                depth_of_field
                    .before(temporal_anti_alias)
                    .in_set(Core3dSystems::EarlyPostProcess),
            );
    }
}

fn missing_support(render_world: &World) -> Option<&'static str> {
    let adapter = render_world.resource::<RenderAdapter>();
    let flags = adapter.get_downlevel_capabilities().flags;
    let storage_format = adapter
        .get_texture_format_features(TextureFormat::Rgba16Float)
        .allowed_usages
        .contains(TextureUsages::STORAGE_BINDING);
    // Use the limits of the device instead of the adapter, to respect `WGPU_SETTINGS_PRIO`.
    let limits = render_world.resource::<RenderDevice>().limits();
    if !flags.contains(DownlevelFlags::COMPUTE_SHADERS) {
        Some("compute shaders")
    } else if !flags.contains(DownlevelFlags::INDIRECT_EXECUTION) {
        Some("indirect draws")
    } else if !flags.contains(DownlevelFlags::VERTEX_STORAGE) {
        Some("storage buffers in vertex shaders")
    } else if !storage_format || limits.max_storage_textures_per_shader_stage < 2 {
        Some("two TextureFormat::Rgba16Float storage textures")
    } else if limits.max_storage_buffers_per_shader_stage < 2 {
        Some("two storage buffers")
    } else {
        None
    }
}

fn clear_reset(mut cameras: Query<&mut DepthOfField>) {
    for mut settings in &mut cameras {
        if settings.reset {
            settings.reset = false;
        }
    }
}
