use bevy::{
    core_pipeline::prepass::MotionVectorPrepass,
    image::ToExtents,
    prelude::*,
    render::{
        render_resource::{
            Buffer, BufferDescriptor, BufferInitDescriptor, BufferUsages, DrawIndirectArgs,
            PipelineCache, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
            TextureView,
        },
        renderer::{RenderDevice, RenderQueue},
        texture::{CachedTexture, TextureCache},
    },
};

use crate::{pipeline::CompositePipelineIds, uniform::DepthOfFieldUniform};

/// Pixels of the half size image along each side of a tile.
pub(crate) const TILE_SIZE: u32 = 8;
/// The format of the textures between the passes.
pub(crate) const FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// The format of how much of the background is guessed.
pub(crate) const GUESSED_FORMAT: TextureFormat = TextureFormat::R8Unorm;

/// The format of the half size motion vectors: two half floats packed into one number, as not every
/// GPU can write a texture of two half floats from a compute shader.
pub(crate) const MOTION_FORMAT: TextureFormat = TextureFormat::R32Uint;

/// The bytes of a `Light` in `light.wesl`.
const LIGHT_SIZE: u64 = 32;
/// There is room for lights in one of this many pixels of the half size image. When there are more,
/// which are drawn can change from frame to frame.
const PIXELS_PER_LIGHT: u64 = 8;

/// The textures between the passes.
#[derive(Component)]
pub struct DepthOfFieldTextures {
    pub(crate) half_image: CachedTexture,
    /// Without the lights that are drawn separately.
    pub(crate) image_without_lights: CachedTexture,
    pub(crate) quarter_image: CachedTexture,
    /// See `QuarterLayers` in `gather.wesl`.
    pub(crate) quarter_layers: [CachedTexture; 3],
    pub(crate) tiles: CachedTexture,
    pub(crate) dilated_tiles: CachedTexture,
    pub(crate) layers: LayerTextures,
    pub(crate) smoothed_layers: LayerTextures,
}

/// See `Layers` in `layers.wesl`.
pub(crate) struct LayerTextures {
    pub(crate) background: CachedTexture,
    pub(crate) foreground: CachedTexture,
    pub(crate) guessed: CachedTexture,
}

/// The half size image averaged over the frames up to the last one, and up to this one. Only with
/// motion vectors, and without MSAA.
///
/// This doesn't use the [`TextureCache`], which could give a view the history of another.
#[derive(Component)]
pub struct DepthOfFieldHistory {
    textures: [TextureView; 2],
    /// What the passes after `temporal_filter.wesl` use instead of the half size image.
    pub(crate) filtered_image: TextureView,
    pub(crate) half_motion: TextureView,
    size: UVec2,
    /// Which of the textures is of this frame.
    current: usize,
}

impl DepthOfFieldHistory {
    pub(crate) fn last(&self) -> &TextureView {
        &self.textures[1 - self.current]
    }

    pub(crate) fn current(&self) -> &TextureView {
        &self.textures[self.current]
    }
}

/// The small bright things that `find_lights.wesl` found, and the arguments to draw them.
#[derive(Component)]
pub struct DepthOfFieldLights {
    pub(crate) lights: Buffer,
    pub(crate) draw_arguments: Buffer,
    half_size: UVec2,
}

fn texture_descriptor(
    label: &'static str,
    size: UVec2,
    format: TextureFormat,
    usage: TextureUsages,
) -> TextureDescriptor<'static> {
    TextureDescriptor {
        label: Some(label),
        size: size.to_extents(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: usage | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    }
}

/// Lets the passes read the depth texture.
pub(crate) fn configure_depth_usages(mut cameras: Query<&mut Camera3d, With<DepthOfFieldUniform>>) {
    for mut camera in &mut cameras {
        camera.depth_texture_usages.0 |= TextureUsages::TEXTURE_BINDING.bits();
    }
}

/// When the GPU was lost and recovered, removes what was made on the old one.
pub(crate) fn remove_lost_resources(
    mut commands: Commands,
    views: Query<Entity, Or<(With<DepthOfFieldHistory>, With<DepthOfFieldLights>)>>,
) {
    for view in &views {
        commands
            .entity(view)
            .remove::<(DepthOfFieldHistory, DepthOfFieldLights)>();
    }
}

pub(crate) fn prepare_textures(
    mut commands: Commands,
    device: Res<RenderDevice>,
    mut cache: ResMut<TextureCache>,
    views: Query<(Entity, &DepthOfFieldUniform)>,
) {
    for (view, uniform) in &views {
        let half_size = uniform.half_size();
        let quarter_size = uniform.quarter_size();
        let tile_count = uniform.tile_count();
        let mut storage = |label, size| {
            cache.get(
                &device,
                texture_descriptor(label, size, FORMAT, TextureUsages::STORAGE_BINDING),
            )
        };
        let half_image = storage("dof_half_image", half_size);
        let image_without_lights = storage("dof_image_without_lights", half_size);
        let quarter_image = storage("dof_quarter_image", quarter_size);
        let tiles = storage("dof_tiles", tile_count);
        let dilated_tiles = storage("dof_dilated_tiles", tile_count);
        let quarter_layers = [
            "dof_quarter_background",
            "dof_quarter_foreground",
            "dof_quarter_guess",
        ]
        .map(|label| {
            let usage = TextureUsages::RENDER_ATTACHMENT;
            cache.get(
                &device,
                texture_descriptor(label, quarter_size, FORMAT, usage),
            )
        });
        let mut attachment = |label, format| {
            cache.get(
                &device,
                texture_descriptor(label, half_size, format, TextureUsages::RENDER_ATTACHMENT),
            )
        };
        commands.entity(view).insert(DepthOfFieldTextures {
            half_image,
            image_without_lights,
            quarter_image,
            quarter_layers,
            tiles,
            dilated_tiles,
            layers: LayerTextures {
                background: attachment("dof_background", FORMAT),
                foreground: attachment("dof_foreground", FORMAT),
                guessed: attachment("dof_guessed", GUESSED_FORMAT),
            },
            smoothed_layers: LayerTextures {
                background: attachment("dof_smoothed_background", FORMAT),
                foreground: attachment("dof_smoothed_foreground", FORMAT),
                guessed: attachment("dof_smoothed_guessed", GUESSED_FORMAT),
            },
        });
    }
}

pub(crate) fn prepare_history(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    mut views: Query<(
        Entity,
        &DepthOfFieldUniform,
        &CompositePipelineIds,
        &Msaa,
        Has<MotionVectorPrepass>,
        Option<&mut DepthOfFieldHistory>,
    )>,
) {
    for (view, uniform, composite, msaa, has_motion_vectors, history) in &mut views {
        // While the pipeline isn't ready nothing is drawn, and the history would fall behind.
        let is_ready = [composite.composite, composite.draw_lights]
            .iter()
            .all(|&id| pipeline_cache.get_render_pipeline(id).is_some());
        if !has_motion_vectors || *msaa != Msaa::Off || !is_ready {
            if history.is_some() {
                commands.entity(view).remove::<DepthOfFieldHistory>();
            }
            continue;
        }
        let size = uniform.half_size();
        if let Some(mut history) = history
            && history.size == size
        {
            history.current = 1 - history.current;
            continue;
        }
        // New textures are all 0, which `temporal_filter.wesl` takes for no history.
        let texture = |label, format| {
            device
                .create_texture(&texture_descriptor(
                    label,
                    size,
                    format,
                    TextureUsages::STORAGE_BINDING,
                ))
                .create_view(&default())
        };
        commands.entity(view).insert(DepthOfFieldHistory {
            textures: ["dof_history_a", "dof_history_b"].map(|label| texture(label, FORMAT)),
            filtered_image: texture("dof_filtered_image", FORMAT),
            half_motion: texture("dof_half_motion", MOTION_FORMAT),
            size,
            current: 0,
        });
    }
}

pub(crate) fn prepare_lights(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    views: Query<(Entity, &DepthOfFieldUniform, Option<&DepthOfFieldLights>)>,
) {
    // Four corners each, and no lights yet.
    let arguments = DrawIndirectArgs {
        vertex_count: 4,
        ..default()
    };
    for (view, uniform, lights) in &views {
        let half_size = uniform.half_size();
        if let Some(lights) = lights
            && lights.half_size == half_size
        {
            queue.write_buffer(&lights.draw_arguments, 0, arguments.as_bytes());
            continue;
        }
        let pixels = half_size.x as u64 * half_size.y as u64;
        commands.entity(view).insert(DepthOfFieldLights {
            lights: device.create_buffer(&BufferDescriptor {
                label: Some("dof_lights"),
                size: pixels.div_ceil(PIXELS_PER_LIGHT) * LIGHT_SIZE,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            draw_arguments: device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("dof_draw_arguments"),
                contents: arguments.as_bytes(),
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            }),
            half_size,
        });
    }
}
