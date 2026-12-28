//! Evaluation scenes for depth of field: this crate's, Bevy's own, and a ground truth. For how to use
//! the crate, see the `depth_of_field` example instead.
//!
//! These environment variables change what it does:
//!
//! - `DOF_SCENE`: `portrait` (a subject in focus between things near and far, by day, the default),
//!   `night` (the same, dark, before many small bright lights), or `plain` (by day, without the
//!   checks, which shows whether edges are smooth by themselves). `courtyard` and
//!   `courtyard_night` are less artificial: flight helmets in Sponza, by day, and by night under
//!   strings of lights, with ambient occlusion, contact shadows and reflections. They need
//!   `report/fetch_assets.py` run first.
//! - `DOF_IMPL`: `new` (this crate, the default), `old` (Bevy's, in its bokeh mode), `off`, or
//!   `truth`: the average of `DOF_LENS` views (256 by default, 2048 at night) from points across the lens.
//! - `DOF_OUT=name`: renders offscreen without a window, saves `out/<name>.hdr16` and exits. That is
//!   the linear image before tonemapping: width and height as little-endian u32, then rows of RGBA
//!   half floats. `report/compare.py` reads it. Without this or `DOF_TIMING`, opens a window: Space
//!   switches implementation, up and down move the focus, left and right change the f-number.
//! - `DOF_SIZE=WxH`: the offscreen size, 1280x720 by default.
//! - `DOF_FRAMES=n`: saves n frames in a row, as `<name>-0`, `<name>-1` and so on.
//! - `DOF_ORBIT=1`: over those frames, the camera swings to both sides around what is in focus.
//!   `DOF_DOLLY=1`: it moves toward it, and the focus follows.
//! - `DOF_TAA=1`: temporal antialiasing. The ground truth is antialiased by the average instead.
//!   `DOF_MSAA=1`: 4x MSAA, but not in the courtyard.
//! - `DOF_HALF=1`: this crate blurs a half size image instead of a quarter size one.
//! - `DOF_FOV`: the vertical field of view in degrees, 20 by default.
//! - `DOF_FSTOP`, `DOF_FOCUS`, `DOF_BLADES`, `DOF_ROTATION` (in degrees), `DOF_SAMPLES`,
//!   `DOF_MAX_BLUR`: settings. The f-number is 1.4 by default, and the focus 4 m, or 2.6 m in the
//!   courtyard. The ground truth has no largest blur, so it can't be compared where that is reached.
//! - `DOF_TIMING=1`: renders offscreen without saving, and logs the GPU time of depth of field every
//!   120 frames, for `DOF_FRAMES` frames, 600 by default.

mod config;
mod scenes;
mod timing;

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::ScheduleRunnerPlugin,
    asset::{RecursiveDependencyLoadState, RenderAssetUsages},
    camera::{CameraProjection, Hdr, RenderTarget, SubCameraView},
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::FrameCount,
    image::ToExtents,
    math::{Vec3A, ops},
    pbr::DefaultOpaqueRendererMethod,
    post_process::dof as builtin,
    prelude::*,
    render::{
        Render, RenderApp, RenderPlugin, RenderSystems,
        extract_resource::ExtractResource,
        render_resource::{
            CachedPipelineState, PipelineCache, TextureDimension, TextureFormat, TextureUsages,
        },
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_dof::{DepthOfField, DepthOfFieldPlugin};
use config::{CONFIG, Impl, Scene};
use scenes::{adjust_materials, courtyard, portrait};
use std::{
    f32::consts::PI,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

/// Frames rendered before the first is saved, once everything has loaded, for temporal antialiasing to
/// settle.
const WARM_UP: i32 = 32;
/// A full frame sensor: with the default field of view, a 68 mm lens.
const SENSOR_HEIGHT: f32 = 0.024;

/// The image rendered to, when there is no window.
#[derive(Resource)]
struct Offscreen(Handle<Image>);

fn main() {
    let mut plugins = DefaultPlugins
        .set(RenderPlugin {
            synchronous_pipeline_compilation: CONFIG.offscreen(),
            ..default()
        })
        // Without Cargo, Bevy would look beside the executable.
        .set(AssetPlugin {
            file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").into(),
            ..default()
        });
    if CONFIG.offscreen() {
        plugins = plugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>()
            .add(ScheduleRunnerPlugin::run_loop(Duration::ZERO));
    }
    let mut app = App::new();
    app.add_plugins((plugins, DepthOfFieldPlugin))
        .insert_resource(CONFIG.implementation)
        .init_resource::<Loading>()
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(GlobalAmbientLight::NONE)
        .add_systems(Startup, setup)
        .add_systems(Update, stop_if_not_found);
    if CONFIG.scene.in_courtyard() {
        app.insert_resource(DefaultOpaqueRendererMethod::deferred())
            .add_systems(Update, adjust_materials);
    }
    if CONFIG.offscreen() {
        let ready = PipelinesReady::default();
        app.sub_app_mut(RenderApp)
            .insert_resource(ready.clone())
            .add_systems(Render, check_pipelines.in_set(RenderSystems::Cleanup));
        app.insert_resource(ready)
            .init_resource::<Frame>()
            .init_resource::<Captures>()
            .add_systems(
                Update,
                (count_frame, (move_camera, move_over_lens, capture))
                    .chain()
                    .run_if(loaded),
            );
        if CONFIG.timing {
            app.add_plugins(timing::plugin);
        }
    } else {
        app.add_systems(Update, controls);
    }
    app.run();
}

/// What has to load before the first frame counts.
#[derive(Resource, Default)]
struct Loading(Vec<UntypedHandle>);

fn loaded(loading: Res<Loading>, assets: Res<AssetServer>) -> bool {
    loading
        .0
        .iter()
        .all(|asset| assets.is_loaded_with_dependencies(asset))
}

/// Whether no pipeline is waiting for its shader.
#[derive(Resource, Default, Clone)]
struct PipelinesReady(Arc<AtomicBool>);

/// Effects whose pipelines aren't ready are skipped without a word, so the image would lack them.
fn check_pipelines(ready: Res<PipelinesReady>, pipelines: Res<PipelineCache>) {
    // One that failed because its shader hasn't loaded yet is waiting to try again.
    let is_ready = pipelines.waiting_pipelines().next().is_none();
    if is_ready {
        for pipeline in pipelines.pipelines() {
            if let CachedPipelineState::Err(error) = &pipeline.state {
                error!("{error}");
                std::process::exit(1);
            }
        }
    }
    ready.0.store(is_ready, Ordering::Relaxed);
}

/// The frame that is rendered next, counted from the first that is saved.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
struct Frame(i32);

impl Default for Frame {
    fn default() -> Self {
        Self(-WARM_UP - 1)
    }
}

fn count_frame(
    mut frame: ResMut<Frame>,
    ready: Res<PipelinesReady>,
    mut frame_count: ResMut<FrameCount>,
    mut antialiasing: Query<&mut TemporalAntiAliasing>,
) {
    if frame.0 < 0 && !ready.0.load(Ordering::Relaxed) {
        *frame = default();
    }
    frame.0 += 1;
    // Otherwise, frames from before everything had loaded would remain in the history. The render
    // world is behind by a few frames.
    for mut antialiasing in &mut antialiasing {
        antialiasing.reset = frame.0 < 8 - WARM_UP;
    }
    // Temporal antialiasing goes by this, so that it is the same however long loading took.
    frame_count.0 = (frame.0 + WARM_UP) as u32;
}

fn stop_if_not_found(loading: Res<Loading>, assets: Res<AssetServer>) {
    for asset in &loading.0 {
        if let RecursiveDependencyLoadState::Failed(error) =
            assets.recursive_dependency_load_state(asset)
        {
            error!("{error}");
            error!("Run report/fetch_assets.py to download the models.");
            // `AppExit` would render one more frame, and count as a success for the runner.
            std::process::exit(1);
        }
    }
}

/// Bevy's depth of field with the same lens.
fn builtin_lens(lens: &DepthOfField, width: f32) -> builtin::DepthOfField {
    builtin::DepthOfField {
        mode: builtin::DepthOfFieldMode::Bokeh,
        focal_distance: lens.focal_distance,
        aperture_f_stops: lens.aperture_f_stops,
        sensor_height: lens.sensor_height,
        max_circle_of_confusion_diameter: 2.0 * lens.max_blur * width,
        max_depth: lens.max_depth,
    }
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    implementation: Res<Impl>,
    assets: Res<AssetServer>,
    mut loading: ResMut<Loading>,
) {
    let mut camera = commands.spawn((
        Camera3d::default(),
        Hdr,
        Projection::from(PerspectiveProjection {
            fov: CONFIG.fov,
            ..default()
        }),
        view_from(),
        if CONFIG.msaa {
            Msaa::Sample4
        } else {
            Msaa::Off
        },
    ));
    if CONFIG.taa && *implementation != Impl::Truth {
        camera.insert(TemporalAntiAliasing::default());
    }
    let lens = CONFIG.lens;
    match *implementation {
        Impl::New => {
            camera.insert(lens);
        }
        Impl::Old => {
            camera.insert(builtin_lens(&lens, CONFIG.size.x as f32));
        }
        _ => {}
    }
    let camera_entity = camera.id();
    if CONFIG.offscreen() {
        let mut image = Image::new_fill(
            CONFIG.size.to_extents(),
            TextureDimension::D2,
            &[0; 8],
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.texture_descriptor.usage |= TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_SRC
            | TextureUsages::TEXTURE_BINDING;
        let image = images.add(image);
        camera.insert((RenderTarget::Image(image.clone().into()), Tonemapping::None));
        commands.insert_resource(Offscreen(image));
    }

    if CONFIG.scene.in_courtyard() {
        courtyard(
            &mut commands,
            camera_entity,
            &mut meshes,
            &mut materials,
            &assets,
            &mut loading,
        );
    } else {
        portrait(&mut commands, &mut meshes, &mut materials, &mut images);
    }
}

fn view_from() -> Transform {
    if CONFIG.scene.in_courtyard() {
        // High enough that the lights stay above the helmet in focus.
        return Transform::from_xyz(4.93, 1.87, -0.2)
            .looking_at(Vec3::new(2.4, 1.5, -0.2), Vec3::Y);
    }
    Transform::from_xyz(0.0, 0.6, 4.0).looking_at(Vec3::new(0.0, 0.38, 0.0), Vec3::Y)
}

/// Element `i` of the Halton sequence, which spreads evenly over 0 to 1.
fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

/// Point `i` of the aperture, for a circle of radius 1 or a polygon of the same area.
fn aperture_point(i: u32, blades: u32, rotation: f32) -> Vec2 {
    let inside = |p: Vec2| {
        if blades < 3 {
            return p.length() <= 1.0;
        }
        let half_side = PI / blades as f32;
        let from_middle = (p.to_angle() - rotation).rem_euclid(2.0 * half_side) - half_side;
        let same_area = (half_side / (ops::sin(half_side) * ops::cos(half_side))).sqrt();
        p.length() <= same_area * ops::cos(half_side) / ops::cos(from_middle)
    };
    (1..)
        .map(|k| (Vec2::new(halton(k, 2), halton(k, 3)) * 2.0 - 1.0) * 1.6)
        .filter(|&p| inside(p))
        .nth(i as usize)
        .unwrap()
}

/// A perspective view from a point off the lens's center, which keeps the plane in focus still.
#[derive(Clone, Debug)]
struct OffCenter {
    base: PerspectiveProjection,
    offset: Vec2,
    focus: f32,
    /// Moves the image, by less than a pixel, in normalized device coordinates.
    jitter: Vec2,
}

impl CameraProjection for OffCenter {
    fn get_clip_from_view(&self) -> Mat4 {
        let mut m = self.base.get_clip_from_view();
        m.z_axis.x -= m.x_axis.x * self.offset.x / self.focus;
        m.z_axis.y -= m.y_axis.y * self.offset.y / self.focus;
        m.z_axis.x -= self.jitter.x;
        m.z_axis.y -= self.jitter.y;
        m
    }
    fn get_clip_from_view_for_sub(&self, _: &SubCameraView) -> Mat4 {
        self.get_clip_from_view()
    }
    fn update(&mut self, width: f32, height: f32) {
        self.base.update(width, height);
    }
    fn far(&self) -> f32 {
        self.base.far()
    }
    fn get_frustum_corners(&self, near: f32, far: f32) -> [Vec3A; 8] {
        self.base.get_frustum_corners(near, far)
    }
}

/// Moves the camera over the frames that are saved: around what is in focus, or toward it.
fn move_camera(
    camera: Single<
        (
            &mut Transform,
            Option<&mut DepthOfField>,
            Option<&mut builtin::DepthOfField>,
        ),
        With<Camera3d>,
    >,
    frame: Res<Frame>,
) {
    let done = frame.0 as f32 / CONFIG.frames as f32;
    let mut from = view_from();
    // To the middle of the subject, which is not quite what is in focus.
    let start = CONFIG.scene.subject_distance();
    let subject = from.translation + from.forward() * start;
    let (mut transform, depth_of_field, built_in) = camera.into_inner();
    if CONFIG.orbit {
        let angle = 8.0_f32.to_radians() * ops::sin(2.0 * PI * done);
        from.rotate_around(subject, Quat::from_rotation_y(angle));
        *transform = from;
    } else if CONFIG.dolly {
        let distance = start * 1.5_f32.lerp(0.7, EaseFunction::SmoothStep.sample_clamped(done));
        from.translation = subject - from.forward() * distance;
        *transform = from;
        let focus = CONFIG.lens.focal_distance + distance - start;
        if let Some(mut depth_of_field) = depth_of_field {
            depth_of_field.focal_distance = focus;
        }
        if let Some(mut built_in) = built_in {
            built_in.focal_distance = focus;
        }
    }
}

/// For the ground truth, looks through another point of the lens each frame.
fn move_over_lens(
    mut camera: Single<(&mut Transform, &mut Projection), With<Camera3d>>,
    frame: Res<Frame>,
) {
    if CONFIG.implementation != Impl::Truth {
        return;
    }
    let lens = CONFIG.lens;
    // As for a thin lens that has the field of view when focused at infinity, which is what both
    // implementations assume.
    let focal_length = SENSOR_HEIGHT / (2.0 * ops::tan(CONFIG.fov / 2.0));
    let radius = focal_length / (2.0 * lens.aperture_f_stops) * lens.focal_distance
        / (lens.focal_distance - focal_length);
    let point = frame.0.max(0) as u32;
    let offset = aperture_point(point, lens.blades, lens.rotation) * radius;
    let size = CONFIG.size.as_vec2();
    let jitter = if CONFIG.taa {
        // Unrelated to the point of the lens, which uses bases 2 and 3.
        (Vec2::new(halton(point + 1, 5), halton(point + 1, 7)) * 2.0 - 1.0) / size
    } else {
        Vec2::ZERO
    };
    let from = view_from();
    let (transform, projection) = &mut *camera;
    **transform = from.with_translation(from.transform_point(offset.extend(0.0)));
    **projection = Projection::custom(OffCenter {
        base: PerspectiveProjection {
            fov: CONFIG.fov,
            aspect_ratio: size.x / size.y,
            ..default()
        },
        offset,
        focus: lens.focal_distance,
        jitter,
    });
}

/// The frames captured so far.
#[derive(Resource, Default)]
struct Captures {
    count: u32,
    /// The sum of their values, for the ground truth.
    sum: Vec<f32>,
}

fn capture(
    mut commands: Commands,
    offscreen: Res<Offscreen>,
    frame: Res<Frame>,
    captures: Res<Captures>,
    mut exit: MessageWriter<AppExit>,
) {
    let truth = CONFIG.implementation == Impl::Truth;
    let count = if truth {
        CONFIG.lens_views
    } else {
        CONFIG.frames
    };
    if captures.count == count || CONFIG.timing && frame.0 >= count as i32 {
        exit.write(AppExit::Success);
        return;
    }
    let index = frame.0;
    if CONFIG.timing || index < 0 || index >= count as i32 {
        return;
    }
    commands
        .spawn(Screenshot::image(offscreen.0.clone()))
        .observe(
            move |captured: On<ScreenshotCaptured>, mut captures: ResMut<Captures>| {
                let size = captured.image.size();
                let data = captured
                    .image
                    .data
                    .as_deref()
                    .expect("the capture is empty");
                let name = CONFIG.out.as_deref().unwrap();
                captures.count += 1;
                if truth {
                    captures.sum.resize(data.len() / 2, 0.0);
                    for (sum, half) in captures.sum.iter_mut().zip(data.as_chunks::<2>().0) {
                        *sum += half::f16::from_le_bytes(*half).to_f32();
                    }
                    if captures.count == count {
                        let mean: Vec<u8> = captures
                            .sum
                            .iter()
                            .flat_map(|sum| half::f16::from_f32(sum / count as f32).to_le_bytes())
                            .collect();
                        save(name, size, &mean);
                    }
                } else if count == 1 {
                    save(name, size, data);
                } else {
                    save(&format!("{name}-{index}"), size, data);
                }
            },
        );
}

fn save(name: &str, size: UVec2, data: &[u8]) {
    std::fs::create_dir_all("out").unwrap();
    let mut bytes = Vec::with_capacity(data.len() + 8);
    bytes.extend(size.x.to_le_bytes());
    bytes.extend(size.y.to_le_bytes());
    bytes.extend(data);
    std::fs::write(format!("out/{name}.hdr16"), bytes).unwrap();
}

fn controls(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut window: Single<&mut Window>,
    camera: Single<Entity, With<Camera3d>>,
    mut implementation: ResMut<Impl>,
    mut settings: Local<Option<DepthOfField>>,
) {
    let settings = settings.get_or_insert(CONFIG.lens);
    if keys.just_pressed(KeyCode::Space) {
        *implementation = match *implementation {
            Impl::New => Impl::Old,
            Impl::Old => Impl::Off,
            _ => Impl::New,
        };
        commands
            .entity(*camera)
            .remove::<(DepthOfField, builtin::DepthOfField)>();
    }
    let step = |up, down| {
        let by = keys.pressed(up) as i32 - keys.pressed(down) as i32;
        ops::exp(by as f32 * time.delta_secs())
    };
    settings.focal_distance *= step(KeyCode::ArrowUp, KeyCode::ArrowDown);
    settings.aperture_f_stops *= step(KeyCode::ArrowRight, KeyCode::ArrowLeft);
    let mut camera = commands.entity(*camera);
    match *implementation {
        Impl::New => {
            camera.insert(*settings);
        }
        Impl::Old => {
            camera.insert(builtin_lens(settings, window.physical_width() as f32));
        }
        _ => {}
    }
    window.title = format!(
        "{:?}: focus {:.2} m, f/{:.1} (Space, arrows)",
        *implementation, settings.focal_distance, settings.aperture_f_stops
    );
}
