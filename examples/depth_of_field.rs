//! Depth of field that the arrow keys adjust: up and down move the focus, left and right change the
//! f-number, and Space switches between a round aperture and one of six blades.

use bevy::{
    anti_alias::taa::TemporalAntiAliasing, camera::Hdr, post_process::bloom::Bloom, prelude::*,
};
use bevy_dof::{DepthOfField, DepthOfFieldPlugin};

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, DepthOfFieldPlugin))
        .insert_resource(ClearColor(Color::BLACK))
        .add_systems(Startup, setup)
        .add_systems(Update, (adjust_lens, update_text).chain())
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0.0, 1.2, 6.0).looking_at(Vec3::new(0.0, 0.7, 0.0), Vec3::Y),
        // Shallower than most lenses, to show the effect.
        DepthOfField {
            focal_distance: 6.0,
            aperture_f_stops: 0.2,
            ..default()
        },
        // Lights brighter than white make bright discs.
        Hdr,
        Bloom::NATURAL,
        // With the motion vectors that this requires, depth of field flickers less too.
        TemporalAntiAliasing::default(),
        Msaa::Off,
    ));

    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(40.0, 80.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.3, 0.3, 0.35))),
    ));
    let sphere = meshes.add(Sphere::new(0.5));
    for i in 0..9 {
        let color = Color::hsl(i as f32 * 40.0, 0.7, 0.5);
        commands.spawn((
            Mesh3d(sphere.clone()),
            MeshMaterial3d(materials.add(color)),
            Transform::from_xyz(i as f32 * 0.9 - 3.6, 0.5, 3.0 - i as f32 * 1.5),
        ));
    }
    let bulb = meshes.add(Sphere::new(0.04));
    let glow = materials.add(StandardMaterial {
        emissive: LinearRgba::rgb(60.0, 30.0, 10.0),
        ..default()
    });
    for i in 0..40 {
        commands.spawn((
            Mesh3d(bulb.clone()),
            MeshMaterial3d(glow.clone()),
            Transform::from_xyz(
                (i % 10) as f32 * 2.0 - 9.0,
                1.5 + (i / 10) as f32,
                -12.0 - (i % 7) as f32,
            ),
        ));
    }
    commands.spawn((
        DirectionalLight {
            illuminance: 2000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(3.0, 5.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    commands.spawn((
        Text::default(),
        Node {
            position_type: PositionType::Absolute,
            top: px(12),
            left: px(12),
            ..default()
        },
    ));
}

fn adjust_lens(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut depth_of_field: Single<&mut DepthOfField>,
) {
    let step = |up, down| {
        let by = keys.pressed(up) as i32 - keys.pressed(down) as i32;
        ops::exp(by as f32 * time.delta_secs())
    };
    depth_of_field.focal_distance *= step(KeyCode::ArrowUp, KeyCode::ArrowDown);
    depth_of_field.aperture_f_stops *= step(KeyCode::ArrowRight, KeyCode::ArrowLeft);
    if keys.just_pressed(KeyCode::Space) {
        depth_of_field.blades = if depth_of_field.blades == 0 { 6 } else { 0 };
    }
}

fn update_text(depth_of_field: Single<&DepthOfField>, mut text: Single<&mut Text>) {
    text.0 = format!(
        "Focus (up, down): {:.1} m\nF-number (left, right): f/{:.2}\nBlades (Space): {}",
        depth_of_field.focal_distance, depth_of_field.aperture_f_stops, depth_of_field.blades
    );
}
