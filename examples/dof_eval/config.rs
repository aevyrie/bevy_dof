//! What the environment variables ask for.

use crate::SENSOR_HEIGHT;
use bevy::prelude::*;
use bevy_dof::{DepthOfField, DepthOfFieldResolution};
use std::{str::FromStr, sync::LazyLock};

/// See the example's own documentation.
pub struct Config {
    pub scene: Scene,
    pub implementation: Impl,
    pub out: Option<String>,
    pub size: UVec2,
    /// The vertical field of view, in radians.
    pub fov: f32,
    pub frames: u32,
    pub lens_views: u32,
    pub orbit: bool,
    pub dolly: bool,
    pub taa: bool,
    pub msaa: bool,
    pub timing: bool,
    pub lens: DepthOfField,
}

pub static CONFIG: LazyLock<Config> = LazyLock::new(Config::from_env);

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
            fov: setting::<f32>("DOF_FOV", 20.0).to_radians(),
            frames: setting("DOF_FRAMES", if timing { 600 } else { 1 }),
            lens_views: setting("DOF_LENS", if scene.at_night() { 2048 } else { 256 }),
            orbit: flag("DOF_ORBIT"),
            dolly: flag("DOF_DOLLY"),
            taa: flag("DOF_TAA"),
            msaa: flag("DOF_MSAA"),
            timing,
            lens: DepthOfField {
                focal_distance: setting("DOF_FOCUS", if scene.in_courtyard() { 2.48 } else { 4.0 }),
                aperture_f_stops: setting("DOF_FSTOP", 1.4),
                sensor_height: SENSOR_HEIGHT,
                blades: setting("DOF_BLADES", 0),
                rotation: setting::<f32>("DOF_ROTATION", 0.0).to_radians(),
                samples: setting("DOF_SAMPLES", defaults.samples),
                max_blur: setting("DOF_MAX_BLUR", defaults.max_blur),
                resolution: if flag("DOF_HALF") {
                    DepthOfFieldResolution::Half
                } else {
                    DepthOfFieldResolution::Quarter
                },
                ..defaults
            },
        };
        assert!(
            !(config.taa && config.msaa),
            "DOF_TAA and DOF_MSAA don't go together"
        );
        assert!(
            !(config.msaa && scene.in_courtyard()),
            "DOF_MSAA doesn't go with the courtyard, which is rendered deferred"
        );
        assert!(
            !(config.orbit && config.dolly),
            "DOF_ORBIT and DOF_DOLLY don't go together"
        );
        assert!(
            implementation != Impl::Truth || config.out.is_some(),
            "DOF_IMPL=truth needs DOF_OUT"
        );
        assert!(
            implementation != Impl::Truth || !(config.orbit || config.dolly || config.frames > 1),
            "DOF_IMPL=truth is of one frame of a still camera"
        );
        assert!(
            !timing || matches!(implementation, Impl::New | Impl::Old) && config.frames >= 240,
            "DOF_TIMING needs DOF_IMPL=new or old, and at least 240 frames"
        );
        assert!(
            config.frames > 0 && config.lens_views > 0,
            "DOF_FRAMES and DOF_LENS are at least 1"
        );
        config
    }

    /// Whether there is no window.
    pub fn offscreen(&self) -> bool {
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
pub enum Scene {
    Portrait,
    Night,
    Plain,
    Courtyard,
    CourtyardNight,
}

impl Scene {
    pub fn in_courtyard(self) -> bool {
        matches!(self, Self::Courtyard | Self::CourtyardNight)
    }

    /// The distance to the middle of what is in focus, from where the camera starts.
    pub fn subject_distance(self) -> f32 {
        if self.in_courtyard() { 2.6 } else { 4.0 }
    }

    pub fn at_night(self) -> bool {
        matches!(self, Self::Night | Self::CourtyardNight)
    }
}

#[derive(Resource, Clone, Copy, PartialEq, Debug)]
pub enum Impl {
    New,
    Old,
    Off,
    Truth,
}
