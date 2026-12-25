use bevy::{
    ecs::{query::QueryItem, system::lifetimeless::Read},
    math::ops,
    prelude::*,
    render::{
        RenderApp, extract_component::ExtractComponent, render_resource::ShaderType,
        sync_component::SyncComponent,
    },
};
use core::f32::consts::PI;

use crate::{
    DepthOfField, DepthOfFieldResolution,
    pipeline::CompositePipelineIds,
    resources::{DepthOfFieldHistory, DepthOfFieldLights, DepthOfFieldTextures, TILE_SIZE},
};

/// A distance far enough to be infinity, which not every platform can give a shader.
const FAR: f32 = 1e9;
/// Limits on [`DepthOfField::max_blur`] and [`DepthOfField::samples`], as with much more the GPU can
/// take so long that the system resets it.
const MAX_BLUR: f32 = 0.1;
const MAX_SAMPLES: u32 = 256;

/// [`DepthOfField`] on the GPU. Must match `DepthOfField` in `utils.wesl`.
#[derive(Component, ShaderType, Clone, Copy, Debug)]
pub struct DepthOfFieldUniform {
    /// The clip matrix's elements that turn depth into a distance: `z_axis.z`, `w_axis.z`,
    /// `z_axis.w` and `w_axis.w`.
    depth_from_view: Vec4,
    /// Where the camera's viewport starts, and its size, in pixels.
    pub(crate) viewport: UVec4,
    focal_distance: f32,
    /// What a distance from the focus is multiplied by for a blur radius in pixels of the small
    /// image. In a perspective view, that is then multiplied by the focal distance over the distance.
    blur_scale: f32,
    max_depth: f32,
    /// The largest blur radius, in pixels of the small image.
    max_radius: f32,
    samples: u32,
    /// Sides of the aperture. Under 3 is a circle.
    blades: u32,
    /// From 0 for straight sides to 1 for a circle.
    roundness: f32,
    rotation: f32,
    /// The distance from the aperture's center to the middle of a side, before rounding, for an
    /// aperture with the area of a circle of radius 1.
    aperture_apothem: f32,
    /// The distance from the aperture's center to a corner, after rounding.
    aperture_reach: f32,
    /// Whether to forget the last frames.
    reset: u32,
    /// Pixels of the full size image in each pixel of the shrunk one, to each side.
    scale: u32,
}

/// Like [`f32::clamp`], but NaN becomes `low`.
fn clamp(value: f32, low: f32, high: f32) -> f32 {
    if value.is_nan() {
        low
    } else {
        value.clamp(low, high)
    }
}

impl DepthOfFieldUniform {
    /// `None` if there is nothing to draw.
    fn new(settings: &DepthOfField, projection: &Projection, viewport: URect) -> Option<Self> {
        let size = viewport.size();
        let samples = settings.samples.min(MAX_SAMPLES);
        let max_blur = clamp(settings.max_blur, 0.0, MAX_BLUR);
        if size.x == 0 || size.y == 0 || samples == 0 || max_blur == 0.0 {
            return None;
        }

        let scale = match settings.resolution {
            DepthOfFieldResolution::Half => 2,
            DepthOfFieldResolution::Quarter => 4,
        };
        let focal_distance = clamp(settings.focal_distance, f32::EPSILON, FAR);
        // The height of the view at the focal distance.
        let view_height = match projection {
            Projection::Perspective(p) => 2.0 * focal_distance * ops::tan(0.5 * p.fov),
            Projection::Orthographic(o) => o.area.height(),
            Projection::Custom(_) => {
                once!(warn!(
                    "Depth of field needs a perspective or an orthographic projection."
                ));
                return None;
            }
        };
        let sensor_height = clamp(settings.sensor_height, 0.0, FAR);
        // As in Bevy's, kept finite when focused within the focal length.
        let blur_scale = sensor_height
            / (settings.aperture_f_stops * view_height * (view_height - sensor_height))
                .max(f32::EPSILON);

        let roundness = clamp(settings.roundness, 0.0, 1.0);
        let (aperture_apothem, aperture_reach) = if settings.blades < 3 {
            (1.0, 1.0)
        } else {
            let half_side = PI / settings.blades as f32;
            let apothem = (half_side / ops::tan(half_side)).sqrt();
            let corner = apothem / ops::cos(half_side);
            (apothem, corner.lerp(1.0, roundness))
        };

        let clip_from_view = projection.get_clip_from_view();
        Some(Self {
            depth_from_view: Vec4::new(
                clip_from_view.z_axis.z,
                clip_from_view.w_axis.z,
                clip_from_view.z_axis.w,
                clip_from_view.w_axis.w,
            ),
            viewport: UVec4::new(viewport.min.x, viewport.min.y, size.x, size.y),
            focal_distance,
            // From a diameter as a fraction of the view's height: half for the radius, in
            // pixels of the small image.
            blur_scale: blur_scale * size.y as f32 * 0.5 / scale as f32,
            max_depth: clamp(settings.max_depth, f32::EPSILON, FAR),
            max_radius: max_blur * size.x as f32 / scale as f32,
            samples,
            blades: settings.blades,
            roundness,
            rotation: if settings.rotation.is_finite() {
                settings.rotation
            } else {
                0.0
            },
            aperture_apothem,
            aperture_reach,
            reset: settings.reset as u32,
            scale,
        })
    }

    /// The size of the small image, which covers the viewport.
    pub(crate) fn small_size(&self) -> UVec2 {
        self.viewport.zw().map(|n| n.div_ceil(self.scale))
    }

    /// The size of the coarse image, which covers the small one.
    pub(crate) fn coarse_size(&self) -> UVec2 {
        self.small_size().map(|n| n.div_ceil(2))
    }

    /// The size of the small image in tiles.
    pub(crate) fn tile_count(&self) -> UVec2 {
        self.small_size().map(|n| n.div_ceil(TILE_SIZE))
    }
}

impl SyncComponent<RenderApp> for DepthOfField {
    type Target = (
        DepthOfFieldUniform,
        CompositePipelineIds,
        DepthOfFieldTextures,
        DepthOfFieldHistory,
        DepthOfFieldLights,
    );
}

impl ExtractComponent<RenderApp> for DepthOfField {
    type QueryData = (Read<Self>, Read<Projection>, Read<Camera>);
    type QueryFilter = ();
    type Out = DepthOfFieldUniform;

    fn extract_component(
        (settings, projection, camera): QueryItem<Self::QueryData>,
    ) -> Option<Self::Out> {
        if !camera.is_active {
            return None;
        }
        DepthOfFieldUniform::new(settings, projection, camera.physical_viewport_rect()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::FloatPow;

    const VIEWPORT: URect = URect {
        min: UVec2::new(10, 20),
        max: UVec2::new(1290, 740),
    };

    fn uniform(settings: DepthOfField) -> Option<DepthOfFieldUniform> {
        DepthOfFieldUniform::new(&settings, &Projection::default(), VIEWPORT)
    }

    #[test]
    fn bad_settings_stay_finite() {
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let good = DepthOfField::default();
            for settings in [
                DepthOfField {
                    focal_distance: bad,
                    ..good
                },
                DepthOfField {
                    aperture_f_stops: bad,
                    ..good
                },
                DepthOfField {
                    sensor_height: bad,
                    ..good
                },
                DepthOfField {
                    max_depth: bad,
                    ..good
                },
                DepthOfField {
                    max_blur: bad,
                    ..good
                },
                DepthOfField {
                    roundness: bad,
                    ..good
                },
                DepthOfField {
                    rotation: bad,
                    ..good
                },
            ] {
                let Some(u) = uniform(settings) else {
                    assert_ne!(
                        settings.max_blur, good.max_blur,
                        "{settings:?} draws nothing"
                    );
                    continue;
                };
                for value in [
                    u.focal_distance,
                    u.blur_scale,
                    u.max_depth,
                    u.max_radius,
                    u.roundness,
                    u.rotation,
                    // The radius of something far away, in a perspective view.
                    u.blur_scale * (u.max_depth - u.focal_distance) * u.focal_distance
                        / u.max_depth,
                ] {
                    assert!(value.is_finite(), "{settings:?} gives {u:?}");
                }
                assert!(u.focal_distance > 0.0 && u.max_depth > 0.0 && u.blur_scale >= 0.0);
            }
        }
    }

    #[test]
    fn blur_is_that_of_a_thin_lens() {
        let (focus, distance, f_stops, sensor_height, fov) = (4.0, 9.0, 1.4, 0.024, 0.5);
        let settings = DepthOfField {
            focal_distance: focus,
            aperture_f_stops: f_stops,
            sensor_height,
            resolution: DepthOfFieldResolution::Half,
            ..default()
        };
        let projection = Projection::from(PerspectiveProjection { fov, ..default() });
        let u = DepthOfFieldUniform::new(&settings, &projection, VIEWPORT).unwrap();

        // The field of view is that of the lens when focused at infinity.
        let focal_length = 0.5 * sensor_height / ops::tan(0.5 * fov);
        let on_sensor = focal_length / f_stops * focal_length / (focus - focal_length)
            * (distance - focus)
            / distance;
        // The radius in the small image, as `blur_radius` in `utils.wesl` has it.
        let expected = on_sensor / sensor_height * 720.0 / 4.0;
        let radius = u.blur_scale * (distance - focus) * focus / distance;
        assert!((radius / expected - 1.0).abs() < 1e-4);
    }

    #[test]
    fn orthographic_blur_is_as_documented() {
        let settings = DepthOfField {
            aperture_f_stops: 2.0,
            // Half the view's height.
            sensor_height: 3.0,
            resolution: DepthOfFieldResolution::Half,
            ..default()
        };
        let projection = Projection::from(OrthographicProjection {
            area: Rect::new(-4.0, -3.0, 4.0, 3.0),
            ..OrthographicProjection::default_3d()
        });
        let u = DepthOfFieldUniform::new(&settings, &projection, VIEWPORT).unwrap();
        // 2 units from the focus, the blur is 1 of the view's 6 units wide.
        let radius = u.blur_scale * 2.0;
        assert!((radius - 720.0 / 6.0 / 4.0).abs() < 1e-3);
    }

    #[test]
    fn resolutions_blur_alike() {
        let [half, quarter] = [
            DepthOfFieldResolution::Half,
            DepthOfFieldResolution::Quarter,
        ]
        .map(|resolution| {
            uniform(DepthOfField {
                resolution,
                ..default()
            })
            .unwrap()
        });
        assert_eq!(half.blur_scale, quarter.blur_scale * 2.0);
        assert_eq!(half.max_radius, quarter.max_radius * 2.0);
    }

    #[test]
    fn costly_settings_are_limited() {
        let u = uniform(DepthOfField {
            max_blur: 100.0,
            samples: u32::MAX,
            ..default()
        })
        .unwrap();
        assert_eq!(u.samples, MAX_SAMPLES);
        assert_eq!(u.max_radius, MAX_BLUR * 1280.0 / u.scale as f32);
    }

    #[test]
    fn nothing_to_draw() {
        assert!(
            uniform(DepthOfField {
                samples: 0,
                ..default()
            })
            .is_none()
        );
        assert!(
            uniform(DepthOfField {
                max_blur: 0.0,
                ..default()
            })
            .is_none()
        );
    }

    #[test]
    fn apertures_have_the_area_of_a_circle() {
        for blades in 3..12 {
            let u = uniform(DepthOfField {
                blades,
                ..default()
            })
            .unwrap();
            let half_side = PI / blades as f32;
            let area = blades as f32 * u.aperture_apothem.squared() * ops::tan(half_side);
            assert!((area - PI).abs() < 1e-4, "{blades} blades have area {area}");
            assert!(u.aperture_reach > 1.0);
        }
        let rounded = uniform(DepthOfField {
            blades: 5,
            roundness: 1.0,
            ..default()
        })
        .unwrap();
        assert_eq!(rounded.aperture_reach, 1.0);
    }

    #[test]
    fn small_size_covers_odd_viewports() {
        let viewport = URect::new(0, 0, 1281, 1);
        for (resolution, width) in [
            (DepthOfFieldResolution::Half, 641),
            (DepthOfFieldResolution::Quarter, 321),
        ] {
            let settings = DepthOfField {
                resolution,
                ..default()
            };
            let u = DepthOfFieldUniform::new(&settings, &Projection::default(), viewport).unwrap();
            assert_eq!(u.small_size(), UVec2::new(width, 1));
        }
    }
}
