#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import sys
import time
import torch
import torch.nn.functional as F
import math

from gaussian_mcmc_rasterization import GaussianRasterizationSettings as MCMCSettings
from gaussian_mcmc_rasterization import GaussianRasterizer as MCMCRaster

try:
    from fast_gauss import GaussianRasterizationSettings as fastSettings
    from fast_gauss import GaussianRasterizer as fastRaster
except:
    print(f'fast_gauss not installed! using default gaussian_rasterizer')
    try:
        from diff_gaussian_rasterization import GaussianRasterizationSettings as OSetting
        from diff_gaussian_rasterization import GaussianRasterizer as ORaster
    except:
        print(f"default gaussian rasterizer still not installed! Please install first!")
        sys.exit(-1)
    fastSettings, fastRaster = OSetting, ORaster

# from utils.encodings import STE_binary, STE_multistep
from utils.sh_utils import eval_sh


def stream_render(viewpoint_camera, pc, pipe, bg_color: torch.Tensor, stage="refine", former_feats=None, evaluation=False, following=False, noise=None):
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    world_view_transform = viewpoint_camera.world_view_transform.cuda()
    full_proj_transform = viewpoint_camera.full_proj_transform.cuda()
    camera_center = viewpoint_camera.camera_center.cuda()

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = MCMCSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=world_view_transform,
        projmatrix=full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = MCMCRaster(raster_settings=raster_settings)

    means2D = screenspace_points
    means3D = pc.get_xyz

    if stage == "coarse":
        scales = pc.get_scaling
        rotations = pc.get_rotation
        opacity = pc.get_opacity
        color = pc._features_dc
        color = torch.relu(color)
    elif stage == "refine":
        timestamp = viewpoint_camera.time
        p_time = torch.ones((means3D.shape[0], 1), device='cuda') * timestamp
        time_pe = pc.get_time_pe(p_time)
        if former_feats is None:
            if not evaluation and noise is not None:
                feat = pc.get_time_features(timestamp, following, noise=0) + noise
            else:
                feat = pc.get_time_features(timestamp, following, noise=0)

            feat = pc.get_time_mlp(torch.cat([feat, time_pe], 1))
        else:
            feat = former_feats

        # position_pe = pc.get_xyz_pe(pc._xyz.detach())
        # feat = torch.cat((position_pe, feat), dim=1)

        means3D = means3D + pc.get_deform_mlp(feat)

        cov = pc.get_cov_mlp(feat)
        scales = pc._scaling + cov[:, :3]
        rotations = pc._rotation + cov[:, 3:]
        scales = pc.scaling_activation(scales)
        rotations = pc.rotation_activation(rotations)

        ob_view = pc.get_xyz - viewpoint_camera.camera_center.cuda()
        # ob_view = means3D.detach() - viewpoint_camera.camera_center.cuda()
        ob_dist = ob_view.norm(dim=1, keepdim=True)
        ob_view = ob_view / ob_dist
        local_view_feat = torch.cat([feat, ob_view, ob_dist], dim=1)

        opacity = pc._opacity + pc.get_opacity_mlp(local_view_feat)
        opacity = pc.opacity_activation(opacity)
        # opacity = pc.opacity_activation(pc._opacity)

        rgbo = pc.get_color_mlp(local_view_feat)
        color = torch.relu(pc._features_dc) + rgbo[:, :3]
        # color = torch.relu(pc._features_dc)
    elif stage == "compress":
        timestamp = viewpoint_camera.time
        p_time = torch.ones((means3D.shape[0], 1), device='cuda') * timestamp
        time_pe = pc.get_time_pe(p_time)
        if former_feats is None:
            if not evaluation and noise is not None:
                feat = pc.get_time_features(timestamp, following, noise=0) + noise
            else:
                feat = pc.get_time_features(timestamp, following, noise=0)

            feat = pc.get_time_mlp(torch.cat([feat, time_pe], 1))
        else:
            feat = former_feats

        means3D = means3D.detach() + pc.get_deform_mlp(feat)

        cov = pc.get_cov_mlp(feat)
        scales = pc._scaling.detach() + cov[:, :3]
        rotations = pc._rotation.detach() + cov[:, 3:]
        scales = pc.scaling_activation(scales)
        rotations = pc.rotation_activation(rotations)

        ob_view = pc.get_xyz.detach() - viewpoint_camera.camera_center.cuda()
        ob_dist = ob_view.norm(dim=1, keepdim=True)
        ob_view = ob_view / ob_dist
        local_view_feat = torch.cat([feat, ob_view, ob_dist], dim=1)

        # opacity = pc._opacity + torch.tanh(pc.get_opacity_mlp(local_view_feat))
        opacity = pc._opacity.detach() + pc.get_opacity_mlp(local_view_feat)
        opacity = pc.opacity_activation(opacity)

        rgbo = pc.get_color_mlp(local_view_feat)
        color = torch.relu(pc._features_dc.detach()) + rgbo[:, :3]
    else:
        raise NotImplementedError

    rendered_image, radii, _ = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=None,
        colors_precomp=color,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None)

    if viewpoint_camera.fisheye_mapper is not None:
        newiamge = F.grid_sample(rendered_image.unsqueeze(0), viewpoint_camera.fisheye_mapper.cuda(), mode='bicubic', padding_mode='zeros', align_corners=True)
        rendered_image = F.interpolate(newiamge, size=(int(0.5 * viewpoint_camera.image_height), int(0.5 * viewpoint_camera.image_width)), mode='bicubic', align_corners=True)
        rendered_image = rendered_image.squeeze(0)

    output = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "scales": scales,
        "opacity": opacity
    }
    if stage == "refine":
        output['time_feats'] = feat
    return output


def stream_render_eval(viewpoint_camera, pc, pipe, bg_color: torch.Tensor, stage="refine", former_feats=None, evaluation=False, following=False, noise=None):
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    world_view_transform = viewpoint_camera.world_view_transform.cuda()
    full_proj_transform = viewpoint_camera.full_proj_transform.cuda()
    camera_center = viewpoint_camera.camera_center.cuda()

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = fastSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=world_view_transform,
        projmatrix=full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = fastRaster(raster_settings=raster_settings)

    means2D = screenspace_points
    means3D = pc.get_xyz

    timestamp = viewpoint_camera.time
    p_time = torch.ones((means3D.shape[0], 1), device='cuda') * timestamp
    time_pe = pc.get_time_pe(p_time)

    feat = pc.get_time_features(timestamp, following, noise=0)
    feat = pc.get_time_mlp(torch.cat([feat, time_pe], 1))

    means3D = means3D + pc.get_deform_mlp(feat)

    cov = pc.get_cov_mlp(feat)
    scales = pc._scaling + cov[:, :3]
    rotations = pc._rotation + cov[:, 3:]
    scales = pc.scaling_activation(scales)
    rotations = pc.rotation_activation(rotations)

    ob_view = pc.get_xyz - viewpoint_camera.camera_center.cuda()
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    ob_view = ob_view / ob_dist
    local_view_feat = torch.cat([feat, ob_view, ob_dist], dim=1)

    opacity = pc._opacity + pc.get_opacity_mlp(local_view_feat)
    opacity = pc.opacity_activation(opacity)

    rgbo = pc.get_color_mlp(local_view_feat)
    color = torch.relu(pc._features_dc) + rgbo[:, :3]

    rendered_image, radii = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=None,
        colors_precomp=color,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None)

    if viewpoint_camera.fisheye_mapper is not None:
        newiamge = F.grid_sample(rendered_image.unsqueeze(0), viewpoint_camera.fisheye_mapper.cuda(), mode='bicubic', padding_mode='zeros', align_corners=True)
        rendered_image = F.interpolate(newiamge, size=(int(0.5 * viewpoint_camera.image_height), int(0.5 * viewpoint_camera.image_width)), mode='bicubic', align_corners=True)
        rendered_image = rendered_image.squeeze(0)

    return rendered_image
