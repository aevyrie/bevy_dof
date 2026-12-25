//! What there is to see.

use crate::{CONFIG, Loading, Scene, halton};
use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor, ToExtents},
    math::Affine2,
    pbr::{ContactShadows, ScreenSpaceAmbientOcclusion, ScreenSpaceReflections},
    prelude::*,
    render::render_resource::{TextureDimension, TextureFormat},
};

/// A subject in focus between things near and far, by day or by night.
pub fn portrait(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
) {
    let night = CONFIG.scene.at_night();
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
    let fine = checks(images, 60, 220);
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
pub fn courtyard(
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

/// Gives Sponza's floor a polish, which reflects, and dulls the helmets.
pub fn adjust_materials(
    mut added: Query<(&Mesh3d, &mut MeshMaterial3d<StandardMaterial>), Added<Mesh3d>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for (mesh, mut material) in &mut added {
        let Some(path) = Handle::path(&mesh.0) else {
            continue;
        };
        if path.path().ends_with("FlightHelmet.gltf") {
            // This multiplies its texture. As polished as that is, its edges glint for a frame at a time.
            materials.get_mut(&material.0).unwrap().perceptual_roughness = 2.0;
            continue;
        }
        let label = path.label();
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
