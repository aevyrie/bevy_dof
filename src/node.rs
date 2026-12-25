use bevy::{
    core_pipeline::prepass::ViewPrepassTextures,
    prelude::*,
    render::{
        camera::ExtractedCamera,
        diagnostic::RecordDiagnostics,
        extract_component::{ComponentUniforms, DynamicUniformIndex},
        render_resource::{
            BindGroup, BindGroupEntries, ComputePassDescriptor, LoadOp, Operations, PipelineCache,
            RenderPassColorAttachment, RenderPassDescriptor, StoreOp, TextureView,
        },
        renderer::{RenderContext, ViewQuery},
        view::{Msaa, ViewDepthStencilTexture, ViewTarget},
    },
};

use crate::{
    pipeline::{CompositePipelineId, DepthOfFieldPipelines},
    resources::{DepthOfFieldHistory, DepthOfFieldLights, DepthOfFieldTextures, TILE_SIZE},
    uniform::DepthOfFieldUniform,
};

/// The size of the workgroups of `dilate.wesl`.
const DILATE_WORKGROUP_SIZE: u32 = 8;

fn attachment(view: &TextureView) -> Option<RenderPassColorAttachment<'_>> {
    Some(RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: default(),
    })
}

fn render_pass<'a>(
    label: &'static str,
    color_attachments: &'a [Option<RenderPassColorAttachment<'a>>],
) -> RenderPassDescriptor<'a> {
    RenderPassDescriptor {
        label: Some(label),
        color_attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    }
}

/// Draws the depth of field of one view, in [`Core3dSystems::EarlyPostProcess`].
///
/// Public so that other passes can be ordered before or after it.
///
/// [`Core3dSystems::EarlyPostProcess`]: bevy::core_pipeline::schedule::Core3dSystems::EarlyPostProcess
pub fn depth_of_field(
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewTarget,
        &ViewDepthStencilTexture,
        &Msaa,
        &DepthOfFieldUniform,
        &DynamicUniformIndex<DepthOfFieldUniform>,
        &DepthOfFieldTextures,
        &DepthOfFieldLights,
        &CompositePipelineId,
        Option<(&DepthOfFieldHistory, &ViewPrepassTextures)>,
    )>,
    pipelines: Res<DepthOfFieldPipelines>,
    pipeline_cache: Res<PipelineCache>,
    uniforms: Res<ComponentUniforms<DepthOfFieldUniform>>,
    mut ctx: RenderContext,
) {
    let (
        camera,
        target,
        depth,
        &msaa,
        uniform,
        uniform_index,
        textures,
        lights,
        composite_id,
        history,
    ) = view.into_inner();
    let (downsample_layout, downsample_id) = pipelines.downsample(msaa);
    let (
        Some(downsample),
        Some(dilate),
        Some(temporal_filter),
        Some(find_lights),
        Some(gather),
        Some(smooth_layers),
        Some(draw_lights),
        Some(composite),
        Some(depth),
        Some(settings),
    ) = (
        pipeline_cache.get_compute_pipeline(*downsample_id),
        pipeline_cache.get_compute_pipeline(pipelines.dilate),
        pipeline_cache.get_compute_pipeline(pipelines.temporal_filter),
        pipeline_cache.get_compute_pipeline(pipelines.find_lights),
        pipeline_cache.get_render_pipeline(pipelines.gather),
        pipeline_cache.get_render_pipeline(pipelines.smooth_layers),
        pipeline_cache.get_render_pipeline(pipelines.draw_lights),
        pipeline_cache.get_render_pipeline(composite_id.0),
        depth.attachment.depth_stencil_views().depth_only_view(),
        uniforms.uniforms().binding(),
    )
    else {
        return;
    };

    let device = ctx.render_device().clone();
    let layout = |descriptor| pipeline_cache.get_bind_group_layout(descriptor);
    let settings_offset = [uniform_index.index()];
    let post_process = target.post_process_write();
    let half_image = &textures.half_image.default_view;
    let image_without_lights = &textures.image_without_lights.default_view;
    let tiles = &textures.tiles.default_view;
    let dilated_tiles = &textures.dilated_tiles.default_view;
    let layers = &textures.layers;
    let smoothed_layers = &textures.smoothed_layers;

    let downsample_group = device.create_bind_group(
        "dof_downsample",
        &layout(downsample_layout),
        &BindGroupEntries::sequential((
            settings.clone(),
            post_process.source,
            depth,
            half_image,
            tiles,
        )),
    );
    let dilate_group = device.create_bind_group(
        "dof_dilate",
        &layout(&pipelines.dilate_layout),
        &BindGroupEntries::sequential((settings.clone(), tiles, dilated_tiles)),
    );
    let temporal_filter_group: Option<BindGroup> = history.and_then(|(history, prepass)| {
        Some(device.create_bind_group(
            "dof_temporal_filter",
            &layout(&pipelines.temporal_filter_layout),
            &BindGroupEntries::sequential((
                settings.clone(),
                depth,
                prepass.motion_vectors_view()?,
                half_image,
                history.last(),
                &pipelines.linear_sampler,
                &textures.filtered_image.default_view,
                history.current(),
            )),
        ))
    });
    let filtered_image = if temporal_filter_group.is_some() {
        &textures.filtered_image.default_view
    } else {
        half_image
    };
    let find_lights_group = device.create_bind_group(
        "dof_find_lights",
        &layout(&pipelines.find_lights_layout),
        &BindGroupEntries::sequential((
            filtered_image,
            image_without_lights,
            lights.lights.as_entire_binding(),
            lights.draw_arguments.as_entire_binding(),
        )),
    );
    let gather_group = device.create_bind_group(
        "dof_gather",
        &layout(&pipelines.gather_layout),
        &BindGroupEntries::sequential((settings.clone(), image_without_lights, dilated_tiles)),
    );
    let smooth_layers_group = device.create_bind_group(
        "dof_smooth_layers",
        &layout(&pipelines.smooth_layers_layout),
        &BindGroupEntries::sequential((
            dilated_tiles,
            &layers.background.default_view,
            &layers.foreground.default_view,
            &layers.guessed.default_view,
        )),
    );
    let draw_lights_group = device.create_bind_group(
        "dof_draw_lights",
        &layout(&pipelines.draw_lights_layout),
        &BindGroupEntries::sequential((
            settings.clone(),
            half_image,
            lights.lights.as_entire_binding(),
        )),
    );
    let composite_group = device.create_bind_group(
        "dof_composite",
        &layout(pipelines.composite_layout(msaa)),
        &BindGroupEntries::sequential((
            settings,
            post_process.source,
            depth,
            dilated_tiles,
            &smoothed_layers.background.default_view,
            &smoothed_layers.foreground.default_view,
            &smoothed_layers.guessed.default_view,
            &pipelines.linear_sampler,
        )),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "depth_of_field");

    {
        // A workgroup of all but `dilate.wesl` is a tile.
        let tile_count = uniform.half_size().map(|n| n.div_ceil(TILE_SIZE));
        let dilate_count = tile_count.map(|n| n.div_ceil(DILATE_WORKGROUP_SIZE));
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("dof_compute"),
                timestamp_writes: None,
            });
        pass.set_pipeline(downsample);
        pass.set_bind_group(0, &downsample_group, &settings_offset);
        pass.dispatch_workgroups(tile_count.x, tile_count.y, 1);
        pass.set_pipeline(dilate);
        pass.set_bind_group(0, &dilate_group, &settings_offset);
        pass.dispatch_workgroups(dilate_count.x, dilate_count.y, 1);
        if let Some(group) = &temporal_filter_group {
            pass.set_pipeline(temporal_filter);
            pass.set_bind_group(0, group, &settings_offset);
            pass.dispatch_workgroups(tile_count.x, tile_count.y, 1);
        }
        pass.set_pipeline(find_lights);
        pass.set_bind_group(0, &find_lights_group, &[]);
        pass.dispatch_workgroups(tile_count.x, tile_count.y, 1);
    }

    {
        let targets = [&layers.background, &layers.foreground, &layers.guessed]
            .map(|texture| attachment(&texture.default_view));
        let mut pass = ctx.begin_tracked_render_pass(render_pass("dof_gather", &targets));
        pass.set_render_pipeline(gather);
        pass.set_bind_group(0, &gather_group, &settings_offset);
        pass.draw(0..3, 0..1);
    }

    {
        let targets = [
            &smoothed_layers.background,
            &smoothed_layers.foreground,
            &smoothed_layers.guessed,
        ]
        .map(|texture| attachment(&texture.default_view));
        let mut pass = ctx.begin_tracked_render_pass(render_pass("dof_smooth_layers", &targets));
        pass.set_render_pipeline(smooth_layers);
        pass.set_bind_group(0, &smooth_layers_group, &[]);
        pass.draw(0..3, 0..1);
    }

    {
        let targets = [&smoothed_layers.background, &smoothed_layers.foreground].map(|texture| {
            Some(RenderPassColorAttachment {
                view: &texture.default_view,
                depth_slice: None,
                resolve_target: None,
                // Over what `smooth_layers` drew.
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })
        });
        let mut pass = ctx.begin_tracked_render_pass(render_pass("dof_draw_lights", &targets));
        pass.set_render_pipeline(draw_lights);
        pass.set_bind_group(0, &draw_lights_group, &settings_offset);
        pass.draw_indirect(&lights.draw_arguments, 0);
    }

    {
        let targets = [attachment(post_process.destination)];
        let mut pass = ctx.begin_tracked_render_pass(render_pass("dof_composite", &targets));
        if let Some(viewport) = &camera.viewport {
            pass.set_camera_viewport(viewport);
        }
        pass.set_render_pipeline(composite);
        pass.set_bind_group(0, &composite_group, &settings_offset);
        pass.draw(0..3, 0..1);
    }

    time_span.end(ctx.command_encoder());
}
