//! Evaluation scenes for depth of field: this crate's, Bevy's own, and a ground truth. For how to use
//! the crate, see the `depth_of_field` example instead.
//!
//! These environment variables change what it does:
//!
//! - `DOF_SCENE`: `portrait` (a subject in focus between things near and far, by day, the default)
//!   `night` (the same, dark, before many small bright lights), or `plain` (by day, without the
//!   checks, which shows whether edges are smooth by themselves). `courtyard` and
//!   `courtyard_night` are less artificial: flight helmets in Sponza, by day, and by night under
//!   strings of lights, with ambient occlusion, contact shadows and reflections. They need
//!   `report/fetch_assets.py` run first.
//! - `DOF_IMPL`: `new` (this crate, the default), `old` (Bevy's, in its bokeh mode), `off`, or
//!   `truth`: the average of `DOF_LENS` views (256 by default) from points across the lens.
//! - `DOF_OUT=name`: renders offscreen without a window, saves `out/<name>.hdr16` and exits. That is
//!   the linear image before tonemapping: width and height as little-endian u32, then rows of RGBA
//!   half floats. `report/compare.py` reads it. Without this, opens a window: Space switches
//!   implementation, up and down move the focus, left and right change the f-number.
//! - `DOF_SIZE=WxH`: the offscreen size, 1280x720 by default.
//! - `DOF_FRAMES=n`: saves n frames in a row, as `<name>-0`, `<name>-1` and so on.
//! - `DOF_ORBIT=1`: over those frames, the camera swings to both sides around what is in focus.
//!   `DOF_DOLLY=1`: it moves toward it, and the focus follows (with this crate's depth of field).
//! - `DOF_TAA=1`: temporal antialiasing. The ground truth is antialiased by the average instead.
//!   `DOF_MSAA=1`: 4x MSAA.
//! - `DOF_FSTOP`, `DOF_FOCUS`, `DOF_BLADES`, `DOF_SAMPLES`, `DOF_MAX_BLUR`: settings.
//! - `DOF_TIMING=1`: renders offscreen without saving, and logs the GPU time of depth of field every
//!   120 frames, for `DOF_FRAMES` frames, 600 by default.

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::ScheduleRunnerPlugin,
    asset::{RecursiveDependencyLoadState, RenderAssetUsages},
    camera::{CameraProjection, Hdr, RenderTarget, SubCameraView},
    core_pipeline::tonemapping::Tonemapping,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor, ToExtents},
    math::{Affine2, Vec3A, ops},
    pbr::{
        ContactShadows, DefaultOpaqueRendererMethod, ScreenSpaceAmbientOcclusion,
        ScreenSpaceReflections,
    },
    post_process::dof as builtin,
    prelude::*,
    render::{
        RenderPlugin,
        render_resource::{TextureDimension, TextureFormat, TextureUsages},
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_dof::{DepthOfField, DepthOfFieldPlugin};
use std::{
    f32::consts::PI,
    str::FromStr,
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

/// What the environment variables ask for.
struct Config {
    scene: Scene,
    implementation: Impl,
    out: Option<String>,
    size: UVec2,
    frames: u32,
    lens_views: u32,
    orbit: bool,
    dolly: bool,
    taa: bool,
    msaa: bool,
    timing: bool,
    lens: DepthOfField,
}

static CONFIG: LazyLock<Config> = LazyLock::new(Config::from_env);

impl Config {
    fn from_env() -> Self {
        let scene = match text("DOF_SCENE").as_deref() {
            None | Some("portrait") => Scene::Portrait,
            Some("night") => Scene::Night,
            Some("plain") => Scene::Plain,
            Some("courtyard") => Scene::Courtyard,
            Some("courtyard_night") => Scene::CourtyardNight,
            Some(other) => panic!("DOF_SCENE: there is no scene `{other}`"),
        };
        let implementation = match text("DOF_IMPL").as_deref() {
            None | Some("new") => Impl::New,
            Some("old") => Impl::Old,
            Some("off") => Impl::Off,
            Some("truth") => Impl::Truth,
            Some(other) => panic!("DOF_IMPL: there is no implementation `{other}`"),
        };
        let size = text("DOF_SIZE").map_or(UVec2::new(1280, 720), |size| {
            let (width, height) = size.split_once('x').expect("DOF_SIZE isn't like 1280x720");
            UVec2::new(parse("DOF_SIZE", width), parse("DOF_SIZE", height))
        });
        let timing = flag("DOF_TIMING");
        let defaults = DepthOfField::default();
        let config = Self {
            scene,
            implementation,
            out: text("DOF_OUT"),
            size,
            frames: setting("DOF_FRAMES", if timing { 600 } else { 1 }),
            lens_views: setting("DOF_LENS", 256),
            orbit: flag("DOF_ORBIT"),
            dolly: flag("DOF_DOLLY"),
            taa: flag("DOF_TAA"),
            msaa: flag("DOF_MSAA"),
            timing,
            lens: DepthOfField {
                focal_distance: setting("DOF_FOCUS", if scene.in_courtyard() { 2.6 } else { 4.0 }),
                aperture_f_stops: setting("DOF_FSTOP", 1.4),
                sensor_height: SENSOR_HEIGHT,
                blades: setting("DOF_BLADES", 0),
                samples: setting("DOF_SAMPLES", defaults.samples),
                max_blur: setting("DOF_MAX_BLUR", defaults.max_blur),
                ..defaults
            },
        };
        assert!(
            !(config.taa && config.msaa),
            "DOF_TAA and DOF_MSAA don't go together"
        );
        assert!(
            implementation != Impl::Truth || config.out.is_some(),
            "DOF_IMPL=truth needs DOF_OUT"
        );
        config
    }

    /// Whether there is no window.
    fn offscreen(&self) -> bool {
        self.timing || self.out.is_some()
    }
}

/// An environment variable, or `None` if it is empty or not set.
fn text(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|value| !value.is_empty())
}

fn parse<T: FromStr>(key: &str, value: &str) -> T {
    value
        .parse()
        .unwrap_or_else(|_| panic!("{key}: `{value}` isn't a number it takes"))
}

fn setting<T: FromStr>(key: &str, default: T) -> T {
    text(key).map_or(default, |value| parse(key, &value))
}

fn flag(key: &str) -> bool {
    match text(key).as_deref() {
        None | Some("0") => false,
        Some("1") => true,
        Some(other) => panic!("{key}: `{other}` is neither 0 nor 1"),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Scene {
    Portrait,
    Night,
    Plain,
    Courtyard,
    CourtyardNight,
}

impl Scene {
    fn in_courtyard(self) -> bool {
        matches!(self, Self::Courtyard | Self::CourtyardNight)
    }

    fn at_night(self) -> bool {
        matches!(self, Self::Night | Self::CourtyardNight)
    }
}

#[derive(Resource, Clone, Copy, PartialEq, Debug)]
enum Impl {
    New,
    Old,
    Off,
    Truth,
}

/// Frames rendered before the first is saved: shaders and textures are ready by then, and temporal
/// antialiasing has settled.
const WARM_UP: u32 = 24;
const FOV: f32 = 20.0 * PI / 180.0;
/// A full frame sensor: with this field of view, a 68 mm lens.
const SENSOR_HEIGHT: f32 = 0.024;

/// The image rendered to, when there is no window.
#[derive(Resource)]
struct Offscreen(Handle<Image>);

fn main() {
    let mut plugins = DefaultPlugins.set(RenderPlugin {
        synchronous_pipeline_compilation: CONFIG.offscreen(),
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
            .add_systems(Update, polish_floor);
    }
    if CONFIG.offscreen() {
        app.add_systems(
            Update,
            (move_camera, move_over_lens, capture).run_if(loaded),
        );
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
    windows: Query<&Window>,
    assets: Res<AssetServer>,
    mut loading: ResMut<Loading>,
) {
    let night = CONFIG.scene.at_night();

    let mut camera = commands.spawn((
        Camera3d::default(),
        Hdr,
        Projection::from(PerspectiveProjection {
            fov: FOV,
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
    if windows.is_empty() {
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
        return;
    }

    let checks = |images: &mut Assets<Image>, dark: u8, light: u8| {
        let size = 64;
        let pixels = (0..size * size)
            .flat_map(|i| {
                let v = if (i % size / 8 + i / size / 8) % 2 == 0 {
                    dark
                } else {
                    light
                };
                [v, v, v, 255]
            })
            .collect();
        let mut image = Image::new(
            UVec2::splat(size).to_extents(),
            TextureDimension::D2,
            pixels,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::Repeat,
            mag_filter: ImageFilterMode::Linear,
            ..default()
        });
        images.add(image)
    };
    let fine = checks(&mut images, 60, 220);
    let mut paint = |color: Color| {
        materials.add(StandardMaterial {
            base_color: color,
            perceptual_roughness: 0.8,
            ..default()
        })
    };
    let red = paint(Color::srgb(0.8, 0.12, 0.08));
    let blue = paint(Color::srgb(0.1, 0.25, 0.7));
    let green = paint(Color::srgb(0.15, 0.5, 0.2));
    let white = paint(Color::srgb(0.85, 0.85, 0.8));
    let plain = CONFIG.scene == Scene::Plain;
    let checked = |color: Color, repeat: f32| StandardMaterial {
        base_color: color,
        base_color_texture: (!plain).then(|| fine.clone()),
        perceptual_roughness: 0.9,
        uv_transform: Affine2::from_scale(Vec2::splat(repeat)),
        ..default()
    };
    let floor = materials.add(checked(Color::srgb(0.7, 0.65, 0.6), 10.0));
    let subject = materials.add(checked(Color::srgb(1.0, 0.75, 0.5), 3.0));
    let wall = materials.add(checked(Color::srgb(0.55, 0.65, 0.8), 6.0));

    let ball = meshes.add(Sphere::new(1.0).mesh().uv(64, 32));
    let pole = meshes.add(Cylinder::new(1.0, 1.0).mesh().resolution(48));
    let cube = meshes.add(Cuboid::from_length(1.0));
    let mut add = |mesh: &Handle<Mesh>, material: &Handle<StandardMaterial>, at, scale| {
        commands.spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(at).with_scale(scale),
        ));
    };
    // The subject, in focus, 4 m from the camera, with thin rods beside it.
    add(&ball, &subject, Vec3::new(0.0, 0.3, 0.0), Vec3::splat(0.3));
    for i in 0..4 {
        let at = Vec3::new(0.42 + 0.07 * i as f32, 0.35, 0.0);
        let radius = 0.012 / (1 + i) as f32;
        add(&pole, &white, at, Vec3::new(radius, 0.7, radius));
    }
    // Near things, against what is in focus and what isn't.
    add(
        &pole,
        &red,
        Vec3::new(-0.27, 0.4, 2.2),
        Vec3::new(0.05, 1.6, 0.05),
    );
    add(&ball, &blue, Vec3::new(0.32, 0.28, 2.5), Vec3::splat(0.09));
    // Far things, one in front of another.
    add(
        &pole,
        &green,
        Vec3::new(-0.75, 0.8, -3.0),
        Vec3::new(0.12, 1.6, 0.12),
    );
    add(
        &cube,
        &red,
        Vec3::new(1.1, 0.4, -4.0),
        Vec3::new(0.7, 0.8, 0.7),
    );
    add(
        &cube,
        &floor,
        Vec3::new(0.0, -0.5, -8.0),
        Vec3::new(20.0, 1.0, 24.0),
    );
    if night {
        // Lights from 6 to 20 m beyond the focus, and a few nearer than it.
        let mut bulb = |color: LinearRgba| {
            materials.add(StandardMaterial {
                base_color: Color::BLACK,
                emissive: color * 60.0,
                ..default()
            })
        };
        let colors = [
            bulb(LinearRgba::rgb(1.0, 0.55, 0.2)),
            bulb(LinearRgba::rgb(1.0, 0.8, 0.5)),
            bulb(LinearRgba::rgb(0.3, 0.6, 1.0)),
            bulb(LinearRgba::rgb(1.0, 0.15, 0.1)),
        ];
        for i in 0..70 {
            let (a, b, c) = (halton(i + 1, 2), halton(i + 1, 3), halton(i + 1, 5));
            let distance = 10.0 + 14.0 * c;
            let at = Vec3::new(
                (a - 0.5) * 0.6 * distance,
                0.3 + b * 0.18 * distance,
                4.0 - distance,
            );
            add(&ball, &colors[i as usize % 4], at, Vec3::splat(0.02));
        }
        // A dark backdrop, rather than an empty sky, which Bevy's depth of field doesn't blur.
        let dark = materials.add(Color::srgb(0.01, 0.01, 0.015));
        add(
            &cube,
            &dark,
            Vec3::new(0.0, 5.0, -24.0),
            Vec3::new(60.0, 40.0, 0.2),
        );
        for i in 0..5 {
            let at = Vec3::new(-0.1 + 0.09 * i as f32, 0.62, 2.4 - 0.1 * i as f32);
            add(&ball, &colors[i % 4], at, Vec3::splat(0.0025));
        }
    } else {
        add(
            &cube,
            &wall,
            Vec3::new(0.0, 2.0, -9.0),
            Vec3::new(16.0, 6.0, 0.2),
        );
    }
    commands.spawn((
        DirectionalLight {
            illuminance: if night { 400.0 } else { 9000.0 },
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-3.0, 5.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.insert_resource(GlobalAmbientLight {
        brightness: if night { 20.0 } else { 900.0 },
        ..default()
    });
}

/// Flight helmets in Sponza, by day, or by night under strings of lights.
fn courtyard(
    commands: &mut Commands,
    camera: Entity,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    assets: &AssetServer,
    loading: &mut Loading,
) {
    let night = CONFIG.scene.at_night();
    let sponza = assets.load(GltfAssetLabel::Scene(0).from_asset("models/Sponza/Sponza.gltf"));
    let helmet =
        assets.load(GltfAssetLabel::Scene(0).from_asset("models/FlightHelmet/FlightHelmet.gltf"));
    let diffuse_map = assets.load("environment_maps/pisa_diffuse_rgb9e5_zstd.ktx2");
    let specular_map = assets.load("environment_maps/pisa_specular_rgb9e5_zstd.ktx2");
    loading.0 = vec![
        sponza.clone().untyped(),
        helmet.clone().untyped(),
        diffuse_map.clone().untyped(),
        specular_map.clone().untyped(),
    ];

    commands.entity(camera).insert((
        EnvironmentMapLight {
            diffuse_map,
            specular_map,
            intensity: if night { 160.0 } else { 1800.0 },
            ..default()
        },
        ScreenSpaceAmbientOcclusion::default(),
        ContactShadows::default(),
        ScreenSpaceReflections {
            min_perceptual_roughness: 0.0..0.0,
            ..default()
        },
    ));
    commands.spawn(WorldAssetRoot(sponza));
    // One in focus, one nearer and one farther.
    let plinth = meshes.add(Cylinder::new(0.17, 1.0).mesh().resolution(64));
    let stone = materials.add(StandardMaterial {
        base_color: Color::srgb(0.75, 0.7, 0.62),
        perceptual_roughness: 0.7,
        ..default()
    });
    for (x, z, turn) in [(2.4, -0.2, 1.3), (3.6, 0.13, 1.9), (-0.2, -0.95, 1.4)] {
        commands.spawn((
            WorldAssetRoot(helmet.clone()),
            Transform::from_xyz(x, 1.0, z).with_rotation(Quat::from_rotation_y(turn)),
        ));
        commands.spawn((
            Mesh3d(plinth.clone()),
            MeshMaterial3d(stone.clone()),
            Transform::from_xyz(x, 0.5, z),
        ));
    }

    if !night {
        commands.spawn((
            DirectionalLight {
                illuminance: 20_000.0,
                shadow_maps_enabled: true,
                contact_shadows_enabled: true,
                ..default()
            },
            Transform::default().looking_to(Vec3::new(-0.45, -1.0, 0.1), Vec3::Y),
        ));
        return;
    }
    let bulb = meshes.add(Sphere::new(0.02).mesh().ico(3).unwrap());
    let colors = [(1.0, 0.55, 0.2), (1.0, 0.7, 0.35), (1.0, 0.45, 0.15)].map(|(r, g, b)| {
        materials.add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(r, g, b) * 50.0,
            ..default()
        })
    });
    // Strings of lights across the courtyard, hanging lowest at their middle.
    for string in 0..7 {
        let x = 0.5 - 1.3 * string as f32;
        for i in 0..17 {
            let across = i as f32 / 8.0 - 1.0;
            let y = 1.75 + 0.5 * across * across + 0.12 * (string % 3) as f32;
            let at = Vec3::new(x + 0.4 * across, y, -0.25 + 1.9 * across);
            commands.spawn((
                Mesh3d(bulb.clone()),
                MeshMaterial3d(colors[(i + string) % 3].clone()),
                Transform::from_translation(at),
            ));
        }
        commands.spawn((
            PointLight {
                color: Color::srgb(1.0, 0.7, 0.4),
                intensity: 40_000.0,
                range: 8.0,
                // The nearest ones light what is in focus. Shadows are slow in software.
                shadow_maps_enabled: string < 3,
                contact_shadows_enabled: true,
                ..default()
            },
            Transform::from_xyz(x, 1.6, -0.25),
        ));
    }
    // A key light on the subject.
    commands.spawn((
        PointLight {
            color: Color::srgb(1.0, 0.8, 0.6),
            intensity: 350_000.0,
            range: 6.0,
            shadow_maps_enabled: true,
            contact_shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.6, 2.2, -1.3),
    ));
}

/// Gives Sponza's floor a polish, which reflects.
fn polish_floor(
    mut added: Query<(&Mesh3d, &mut MeshMaterial3d<StandardMaterial>), Added<Mesh3d>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for (mesh, mut material) in &mut added {
        let label = Handle::path(&mesh.0).and_then(|path| path.label());
        if !matches!(label, Some("Mesh0/Primitive45" | "Mesh0/Primitive46")) {
            continue;
        }
        let polished = StandardMaterial {
            perceptual_roughness: 0.3,
            metallic_roughness_texture: None,
            // Its texture has no mipmaps, so a polished floor would sparkle.
            normal_map_texture: None,
            ..materials.get(&material.0).unwrap().clone()
        };
        material.0 = materials.add(polished);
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
fn aperture_point(i: u32, blades: u32) -> Vec2 {
    let inside = |p: Vec2| {
        if blades < 3 {
            return p.length() <= 1.0;
        }
        let half_side = PI / blades as f32;
        let from_middle = p.to_angle().rem_euclid(2.0 * half_side) - half_side;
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
    camera: Single<(&mut Transform, Option<&mut DepthOfField>), With<Camera3d>>,
    mut frame: Local<i32>,
) {
    let done = (*frame - WARM_UP as i32) as f32 / CONFIG.frames as f32;
    *frame += 1;
    let mut from = view_from();
    let focus = CONFIG.lens.focal_distance;
    let subject = from.translation + from.forward() * focus;
    let (mut transform, depth_of_field) = camera.into_inner();
    if CONFIG.orbit {
        let angle = 8.0_f32.to_radians() * ops::sin(2.0 * PI * done);
        from.rotate_around(subject, Quat::from_rotation_y(angle));
        *transform = from;
    } else if CONFIG.dolly {
        let distance = focus * 1.5_f32.lerp(0.7, EaseFunction::SmoothStep.sample_clamped(done));
        from.translation = subject - from.forward() * distance;
        *transform = from;
        if let Some(mut depth_of_field) = depth_of_field {
            depth_of_field.focal_distance = distance;
        }
    }
}

/// For the ground truth, looks through another point of the lens each frame.
fn move_over_lens(
    mut camera: Single<(&mut Transform, &mut Projection), With<Camera3d>>,
    implementation: Res<Impl>,
    mut frame: Local<u32>,
) {
    *frame += 1;
    if *implementation != Impl::Truth {
        return;
    }
    let lens = CONFIG.lens;
    // As for a thin lens that has the field of view when focused at infinity, which is what both
    // implementations assume.
    let focal_length = SENSOR_HEIGHT / (2.0 * ops::tan(FOV / 2.0));
    let radius = focal_length / (2.0 * lens.aperture_f_stops) * lens.focal_distance
        / (lens.focal_distance - focal_length);
    let point = frame.saturating_sub(WARM_UP + 1);
    let offset = aperture_point(point, lens.blades) * radius;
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
            fov: FOV,
            aspect_ratio: size.x / size.y,
            ..default()
        },
        offset,
        focus: lens.focal_distance,
        jitter,
    });
}

/// The sum of the frames captured for the ground truth.
static SUM: Mutex<Vec<f32>> = Mutex::new(Vec::new());
static CAPTURED: AtomicU32 = AtomicU32::new(0);

fn capture(
    mut commands: Commands,
    offscreen: Res<Offscreen>,
    implementation: Res<Impl>,
    mut frame: Local<u32>,
    mut exit: MessageWriter<AppExit>,
) {
    *frame += 1;
    let now = *frame - 1;
    if CONFIG.timing {
        if now >= WARM_UP + CONFIG.frames {
            exit.write(AppExit::Success);
        }
        return;
    }
    let truth = *implementation == Impl::Truth;
    let count: u32 = if truth {
        CONFIG.lens_views
    } else {
        CONFIG.frames
    };
    if CAPTURED.load(Ordering::Acquire) == count {
        exit.write(AppExit::Success);
        return;
    }
    if now < WARM_UP || now >= WARM_UP + count {
        return;
    }
    let index = now - WARM_UP;
    commands
        .spawn(Screenshot::image(offscreen.0.clone()))
        .observe(move |captured: On<ScreenshotCaptured>| {
            let image = &captured.image;
            let data = image.data.as_deref().unwrap_or_default();
            let name = CONFIG.out.as_deref().unwrap();
            if truth {
                let mut sum = SUM.lock().unwrap();
                sum.resize(data.len() / 2, 0.0);
                for (sum, half) in sum.iter_mut().zip(data.as_chunks::<2>().0) {
                    *sum += half::f16::from_le_bytes(*half).to_f32();
                }
                if CAPTURED.load(Ordering::Acquire) + 1 == count {
                    let mean: Vec<u8> = sum
                        .iter()
                        .flat_map(|s| half::f16::from_f32(s / count as f32).to_le_bytes())
                        .collect();
                    save(name, image.size(), &mean);
                }
            } else if count == 1 {
                save(name, image.size(), data);
            } else {
                save(&format!("{name}-{index}"), image.size(), data);
            }
            CAPTURED.fetch_add(1, Ordering::AcqRel);
        });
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
