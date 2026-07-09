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

import torch
import math
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.point_utils import depth_to_normal
from utils.general_utils import build_rotation

def _chunked_forward(module, features, view_dirs, positions, iteration, chunk_size):
    if chunk_size is None or int(chunk_size) <= 0 or features.shape[0] <= int(chunk_size):
        return module(features, view_dirs, positions, iteration=iteration)

    outs = []
    step = int(chunk_size)
    for start in range(0, features.shape[0], step):
        end = min(features.shape[0], start + step)
        outs.append(module(features[start:end], view_dirs[start:end], positions[start:end], iteration=iteration))
    if isinstance(outs[0], tuple):
        tuple_outs = []
        for idx in range(len(outs[0])):
            tuple_outs.append(torch.cat([item[idx] for item in outs], dim=0))
        return tuple(tuple_outs)
    return torch.cat(outs, dim=0)


def _compute_active_indices(viewpoint_camera, means3D, opacity, margin, max_active_points):
    pts = torch.cat([means3D, torch.ones_like(means3D[:, :1])], dim=-1)
    proj = pts @ viewpoint_camera.full_proj_transform
    z = proj[:, -1]
    z_safe = torch.where(z.abs() < 1e-8, torch.full_like(z, 1e-8), z)
    pix = proj[:, :2] / z_safe.unsqueeze(-1)
    active = ((pix > -margin) & (pix < margin)).all(dim=-1) & (z > 0)
    idx = active.nonzero(as_tuple=False).squeeze(-1)
    if max_active_points > 0 and idx.numel() > max_active_points:
        if opacity is not None:
            active_opacity = opacity[idx].reshape(-1)
            _, local_idx = torch.topk(active_opacity, k=max_active_points, largest=True, sorted=False)
            idx = idx[local_idx]
        else:
            idx = idx[:max_active_points]
    return idx

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, iteration = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False,
        # pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        # currently don't support normal consistency loss if use precomputed covariance
        splat2world = pc.get_covariance(scaling_modifier)
        W, H = viewpoint_camera.image_width, viewpoint_camera.image_height
        near, far = viewpoint_camera.znear, viewpoint_camera.zfar
        ndc2pix = torch.tensor([
            [W / 2, 0, 0, (W-1) / 2],
            [0, H / 2, 0, (H-1) / 2],
            [0, 0, far-near, near],
            [0, 0, 0, 1]]).float().cuda().T
        world2pix =  viewpoint_camera.full_proj_transform @ ndc2pix
        cov3D_precomp = (splat2world[:, [0,1,3]] @ world2pix[:,[0,1,3]]).permute(0,2,1).reshape(-1, 9) # column major
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation
    
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    pipe.convert_SHs_python = False
    shs = None
    colors_precomp = None
    spec_chroma = torch.tensor(0.0, device=means3D.device)
    spec_coeff_mean = torch.tensor(0.0, device=means3D.device)
    exposure_gain = torch.tensor(1.0, device=means3D.device)
    if override_color is None:
        need_python_color = (
            (hasattr(pc, 'dichromatic_network') and pc.dichromatic_network is not None)
            or (hasattr(pc, 'color_network') and pc.color_network is not None)
            or (hasattr(pc, 'camera_exposure') and pc.camera_exposure is not None)
            or pipe.convert_SHs_python
        )
        if need_python_color:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            base_color = torch.clamp_min(sh2rgb + 0.5, 0.0)
            features = pc._features_dc.squeeze(1)
            iter_val = 0 if iteration is None else int(iteration)
            chunk_size = int(getattr(pc, "color_chunk_size", 0))
            dichro_start_iter = int(getattr(pc, "dichromatic_start_iter", 0))
            active_margin = float(getattr(pc, "color_frustum_margin", 1.15))
            max_active_points = int(getattr(pc, "color_max_active_points", 0))

            if (
                hasattr(pc, 'dichromatic_network')
                and pc.dichromatic_network is not None
                and iter_val >= dichro_start_iter
            ):
                active_idx = _compute_active_indices(
                    viewpoint_camera,
                    means3D,
                    opacity,
                    active_margin,
                    max_active_points,
                )
                colors_precomp = base_color.clone()
                if active_idx.numel() > 0:
                    diffuse_residual, specular_coeff = _chunked_forward(
                        pc.dichromatic_network,
                        features[active_idx],
                        dir_pp_normalized[active_idx],
                        pc.get_xyz[active_idx],
                        iter_val,
                        chunk_size,
                    )
                    bases = torch.sigmoid(pc.dichromatic_base_logits)
                    if bool(getattr(pc, "phys_specular_mono", False)):
                        bases = bases.mean(dim=1, keepdim=True).expand_as(bases)
                    specular_color = torch.matmul(specular_coeff, bases)
                    colors_precomp[active_idx] = torch.clamp(
                        base_color[active_idx] + diffuse_residual + specular_color,
                        0.0,
                        1.0,
                    )
                    spec_mean = specular_color.mean(dim=-1, keepdim=True)
                    spec_chroma = torch.mean(torch.abs(specular_color - spec_mean))
                    spec_coeff_mean = specular_coeff.mean()
                shs = None
            elif hasattr(pc, 'color_network') and pc.color_network is not None:
                active_idx = _compute_active_indices(
                    viewpoint_camera,
                    means3D,
                    opacity,
                    active_margin,
                    max_active_points,
                )
                colors_precomp = base_color.clone()
                if active_idx.numel() > 0:
                    residual = _chunked_forward(
                        pc.color_network,
                        features[active_idx],
                        dir_pp_normalized[active_idx],
                        pc.get_xyz[active_idx],
                        iter_val,
                        chunk_size,
                    )
                    colors_precomp[active_idx] = torch.clamp(base_color[active_idx] + residual, 0.0, 1.0)
                shs = None
            else:
                colors_precomp = torch.clamp(base_color, 0.0, 1.0)
                shs = None

            if hasattr(pc, 'camera_exposure') and pc.camera_exposure is not None:
                uid = int(getattr(viewpoint_camera, "uid", 0))
                uid = max(0, min(uid, pc.camera_exposure.shape[0] - 1))
                exposure_gain = torch.exp(torch.clamp(pc.camera_exposure[uid:uid+1], -0.4, 0.4)).reshape(1, 1)
                colors_precomp = torch.clamp(colors_precomp * exposure_gain, 0.0, 1.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color
    
    rendered_image, radii, allmap = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp
    )
    
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rets =  {"render": rendered_image,
            "viewspace_points": means2D,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "spec_chroma": spec_chroma,
            "spec_coeff_mean": spec_coeff_mean,
            "exposure_gain": exposure_gain,
    }


    # additional regularizations
    render_alpha = allmap[1:2]

    # get normal map
    # transform normal from view space to world space
    render_normal_view = allmap[2:5]
    render_normal = (render_normal_view.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)
    
    # get median depth map
    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    # get expected depth map
    render_depth_expected = allmap[0:1]
    render_depth_expected = (render_depth_expected / render_alpha)
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
    
    # get depth distortion map
    render_dist = allmap[6:7]

    # psedo surface attributes
    # surf depth is either median or expected by setting depth_ratio to 1 or 0
    # for bounded scene, use median depth, i.e., depth_ratio = 1; 
    # for unbounded scene, use expected depth, i.e., depth_ration = 0, to reduce disk anliasing.
    surf_depth = render_depth_expected * (1-pipe.depth_ratio) + (pipe.depth_ratio) * render_depth_median
    
    # assume the depth points form the 'surface' and generate psudo surface normal for regularizations.
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    # remember to multiply with accum_alpha since render_normal is unnormalized.
    surf_normal = surf_normal * (render_alpha).detach()


    rets.update({
            'rend_alpha': render_alpha,
            'rend_normal': render_normal,
            'rend_normal_view': render_normal_view,
            'rend_dist': render_dist,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
    })
    
    # Apply Screen-Space Refinement if available
    if hasattr(pc, 'refinement_network') and pc.refinement_network is not None:
        # Input: RGB (3) + Depth (1) + Normal (3)
        # Normalize depth and normal for network input
        d_in = render_depth_expected.detach() # Detach geometry to avoid gradients flowing back to geometry
        n_in = render_normal.detach()
        
        # Normalize depth roughly to 0-1
        d_in = d_in / (d_in.max() + 1e-6)
        
        # Network expects [B, C, H, W], here B=1
        rgb_in = rendered_image.unsqueeze(0)
        d_in = d_in.unsqueeze(0)
        n_in = n_in.unsqueeze(0)
        
        residual = pc.refinement_network(rgb_in, d_in, n_in)
        
        # Add residual
        rendered_image = torch.clamp(rendered_image + residual.squeeze(0), 0.0, 1.0)
        rets['render'] = rendered_image

    # Apply late luminance-only adapter if available.
    if (
        hasattr(pc, 'luminance_tail_adapter')
        and pc.luminance_tail_adapter is not None
        and iteration is not None
        and int(iteration) >= int(getattr(pc, "luminance_tail_start_iter", 0))
    ):
        d_in = render_depth_expected.detach()
        n_in = render_normal.detach()
        d_in = d_in / (d_in.max() + 1e-6)
        rgb_in = rendered_image.unsqueeze(0)
        d_in = d_in.unsqueeze(0)
        n_in = n_in.unsqueeze(0)
        gain_logits = pc.luminance_tail_adapter(rgb_in, d_in, n_in)
        max_gain = float(getattr(pc, "luminance_tail_max_gain", 0.08))
        alpha_gate = render_alpha.detach().unsqueeze(0)
        gain = 1.0 + max_gain * gain_logits * alpha_gate
        rendered_image = torch.clamp(rendered_image * gain.squeeze(0), 0.0, 1.0)
        rets['render'] = rendered_image
        rets['luminance_tail_gain_mean'] = float(gain.mean().detach().item())

    return rets
