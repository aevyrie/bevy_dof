use bevy::{
    asset::load_embedded_asset,
    core_pipeline::FullscreenShader,
    prelude::*,
    render::{
        render_resource::{
            BindGroupLayoutDescriptor, BindGroupLayoutEntries, BlendComponent, BlendFactor,
            BlendOperation, BlendState, CachedComputePipelineId, CachedRenderPipelineId,
            ColorTargetState, ColorWrites, ComputePipelineDescriptor, FilterMode, FragmentState,
            PipelineCache, PrimitiveState, PrimitiveTopology, RenderPipelineDescriptor, Sampler,
            SamplerBindingType, SamplerDescriptor, ShaderStages, StorageTextureAccess,
            TextureFormat, TextureSampleType, VertexState,
            binding_types::{
                sampler, storage_buffer_read_only_sized, storage_buffer_sized, texture_2d,
                texture_depth_2d, texture_depth_2d_multisampled, texture_storage_2d,
                uniform_buffer,
            },
        },
        renderer::RenderDevice,
        view::{ExtractedView, Msaa},
    },
};

use crate::{DepthOfFieldUniform, FORMAT, GUESSED_FORMAT};

/// What every view's depth of field shares.
#[derive(Resource)]
pub struct DepthOfFieldPipeline {
    /// Without and with MSAA, whose depth textures bind differently.
    prepare_layouts: [BindGroupLayoutDescriptor; 2],
    pub(crate) dilate_layout: BindGroupLayoutDescriptor,
    pub(crate) steady_layout: BindGroupLayoutDescriptor,
    pub(crate) find_lights_layout: BindGroupLayoutDescriptor,
    pub(crate) gather_layout: BindGroupLayoutDescriptor,
    pub(crate) draw_lights_layout: BindGroupLayoutDescriptor,
    pub(crate) smooth_layout: BindGroupLayoutDescriptor,
    /// Without and with MSAA.
    composite_layouts: [BindGroupLayoutDescriptor; 2],
    pub(crate) linear_sampler: Sampler,
    fullscreen_shader: FullscreenShader,
    shader: Handle<Shader>,
}

impl DepthOfFieldPipeline {
    pub(crate) fn prepare_layout(&self, multisampled: bool) -> &BindGroupLayoutDescriptor {
        &self.prepare_layouts[multisampled as usize]
    }

    pub(crate) fn composite_layout(&self, multisampled: bool) -> &BindGroupLayoutDescriptor {
        &self.composite_layouts[multisampled as usize]
    }
}

pub(crate) fn init_pipeline(
    mut commands: Commands,
    device: Res<RenderDevice>,
    fullscreen_shader: Res<FullscreenShader>,
    assets: Res<AssetServer>,
) {
    let settings = || uniform_buffer::<DepthOfFieldUniform>(true);
    let image = || texture_2d(TextureSampleType::Float { filterable: false });
    let written = || texture_storage_2d(FORMAT, StorageTextureAccess::WriteOnly);
    let depth = |multisampled| {
        if multisampled {
            texture_depth_2d_multisampled()
        } else {
            texture_depth_2d()
        }
    };
    commands.insert_resource(DepthOfFieldPipeline {
        prepare_layouts: [false, true].map(|multisampled| {
            BindGroupLayoutDescriptor::new(
                "dof_prepare_layout",
                &BindGroupLayoutEntries::with_indices(
                    ShaderStages::COMPUTE,
                    (
                        (0, settings()),
                        (1, image()),
                        (2, depth(multisampled)),
                        (8, written()),
                        (9, written()),
                    ),
                ),
            )
        }),
        dilate_layout: BindGroupLayoutDescriptor::new(
            "dof_dilate_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::COMPUTE,
                ((0, settings()), (1, image()), (4, image()), (9, written())),
            ),
        ),
        steady_layout: BindGroupLayoutDescriptor::new(
            "dof_steady_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::COMPUTE,
                (
                    (0, settings()),
                    (2, depth(false)),
                    (3, image()),
                    (7, sampler(SamplerBindingType::Filtering)),
                    (8, written()),
                    (
                        14,
                        texture_2d(TextureSampleType::Float { filterable: true }),
                    ),
                    (15, image()),
                    (16, written()),
                ),
            ),
        ),
        find_lights_layout: BindGroupLayoutDescriptor::new(
            "dof_find_lights_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::COMPUTE,
                (
                    (0, settings()),
                    (3, image()),
                    (8, written()),
                    (11, storage_buffer_sized(false, None)),
                    (12, storage_buffer_sized(false, None)),
                ),
            ),
        ),
        draw_lights_layout: BindGroupLayoutDescriptor::new(
            "dof_draw_lights_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::VERTEX_FRAGMENT,
                (
                    (0, settings()),
                    (3, image()),
                    (13, storage_buffer_read_only_sized(false, None)),
                ),
            ),
        ),
        gather_layout: BindGroupLayoutDescriptor::new(
            "dof_gather_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::FRAGMENT,
                ((0, settings()), (3, image()), (4, image())),
            ),
        ),
        smooth_layout: BindGroupLayoutDescriptor::new(
            "dof_smooth_layout",
            &BindGroupLayoutEntries::with_indices(
                ShaderStages::FRAGMENT,
                ((4, image()), (5, image()), (6, image()), (10, image())),
            ),
        ),
        composite_layouts: [false, true].map(|multisampled| {
            BindGroupLayoutDescriptor::new(
                "dof_composite_layout",
                &BindGroupLayoutEntries::with_indices(
                    ShaderStages::FRAGMENT,
                    (
                        (0, settings()),
                        (1, image()),
                        (2, depth(multisampled)),
                        (4, image()),
                        (5, image()),
                        (6, texture_2d(TextureSampleType::Float { filterable: true })),
                        (7, sampler(SamplerBindingType::Filtering)),
                        (
                            10,
                            texture_2d(TextureSampleType::Float { filterable: true }),
                        ),
                    ),
                ),
            )
        }),
        linear_sampler: device.create_sampler(&SamplerDescriptor {
            label: Some("dof_sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..default()
        }),
        fullscreen_shader: fullscreen_shader.clone(),
        shader: load_embedded_asset!(assets.as_ref(), "depth_of_field.wesl"),
    });
}

/// One view's pipelines.
#[doc(hidden)]
#[derive(Component, Clone)]
pub struct DepthOfFieldPipelines {
    pub(crate) multisampled: bool,
    pub(crate) prepare: CachedComputePipelineId,
    pub(crate) dilate: CachedComputePipelineId,
    /// Only without MSAA.
    pub(crate) steady: Option<CachedComputePipelineId>,
    pub(crate) find_lights: CachedComputePipelineId,
    pub(crate) gather: CachedRenderPipelineId,
    pub(crate) smooth: CachedRenderPipelineId,
    pub(crate) draw_lights: CachedRenderPipelineId,
    pub(crate) composite: CachedRenderPipelineId,
}

pub(crate) fn prepare_pipelines(
    mut commands: Commands,
    cache: Res<PipelineCache>,
    pipeline: Res<DepthOfFieldPipeline>,
    views: Query<(Entity, &ExtractedView, &Msaa), With<DepthOfFieldUniform>>,
    mut made: Local<
        bevy::platform::collections::HashMap<(bool, TextureFormat), DepthOfFieldPipelines>,
    >,
) {
    for (entity, view, msaa) in &views {
        let key = (msaa.samples() > 1, view.target_format);
        let pipelines = made
            .entry(key)
            .or_insert_with(|| pipeline.pipelines(&cache, key.0, key.1));
        commands.entity(entity).insert(pipelines.clone());
    }
}

impl DepthOfFieldPipeline {
    fn pipelines(
        &self,
        cache: &PipelineCache,
        multisampled: bool,
        format: TextureFormat,
    ) -> DepthOfFieldPipelines {
        let mut shader_defs = vec![];
        if multisampled {
            shader_defs.push("MULTISAMPLED".into());
        }
        let compute = |entry_point: &'static str, layout: &BindGroupLayoutDescriptor| {
            let mut shader_defs = shader_defs.clone();
            shader_defs.push("COMPUTE".into());
            cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(format!("dof_{entry_point}").into()),
                layout: vec![layout.clone()],
                shader: self.shader.clone(),
                shader_defs,
                entry_point: Some(entry_point.into()),
                // Every element of workgroup memory is written before it is read.
                zero_initialize_workgroup_memory: false,
                ..default()
            })
        };
        let draw = |entry_point: &'static str,
                    layout: &BindGroupLayoutDescriptor,
                    targets: &[TextureFormat]| {
            cache.queue_render_pipeline(RenderPipelineDescriptor {
                label: Some(format!("dof_{entry_point}").into()),
                layout: vec![layout.clone()],
                vertex: self.fullscreen_shader.to_vertex_state(),
                fragment: Some(FragmentState {
                    shader: self.shader.clone(),
                    shader_defs: shader_defs.clone(),
                    entry_point: Some(entry_point.into()),
                    targets: targets
                        .iter()
                        .map(|&format| {
                            Some(ColorTargetState {
                                format,
                                blend: None,
                                write_mask: ColorWrites::ALL,
                            })
                        })
                        .collect(),
                    ..default()
                }),
                ..default()
            })
        };
        let added = BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        };
        let draw_lights = cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("dof_draw_lights".into()),
            layout: vec![self.draw_lights_layout.clone()],
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: shader_defs.clone(),
                entry_point: Some("light_vertex".into()),
                ..default()
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleStrip,
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs: shader_defs.clone(),
                entry_point: Some("draw_light".into()),
                targets: vec![
                    Some(ColorTargetState {
                        format: FORMAT,
                        blend: Some(BlendState {
                            color: added,
                            alpha: added,
                        }),
                        write_mask: ColorWrites::ALL,
                    });
                    2
                ],
                ..default()
            }),
            ..default()
        });
        DepthOfFieldPipelines {
            multisampled,
            draw_lights,
            steady: (!multisampled).then(|| compute("steady", &self.steady_layout)),
            find_lights: compute("find_lights", &self.find_lights_layout),
            prepare: compute("prepare", self.prepare_layout(multisampled)),
            dilate: compute("dilate", &self.dilate_layout),
            gather: draw(
                "gather",
                &self.gather_layout,
                &[FORMAT, FORMAT, GUESSED_FORMAT],
            ),
            smooth: draw(
                "smooth_layers",
                &self.smooth_layout,
                &[FORMAT, FORMAT, GUESSED_FORMAT],
            ),
            composite: draw("composite", self.composite_layout(multisampled), &[format]),
        }
    }
}
