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

import os
from datetime import datetime
import torch
import torch.nn.functional as F
import numpy as np
from random import randint
from PIL import Image
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, build_rotation
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, render_net_image
from utils.graphics_utils import fov2focal
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def _build_camera_neighbors(cameras, topk):
    if len(cameras) < 2:
        return {}
    centers = torch.stack([cam.camera_center.detach().float() for cam in cameras], dim=0)
    dist = torch.cdist(centers, centers)
    dist.fill_diagonal_(float("inf"))
    sorted_idx = torch.argsort(dist, dim=1)
    k = min(max(1, int(topk)), max(1, len(cameras) - 1))
    uid_to_neighbors = {}
    for i, cam in enumerate(cameras):
        neighbor_uids = [cameras[j].uid for j in sorted_idx[i, :k].tolist()]
        uid_to_neighbors[cam.uid] = neighbor_uids
    return uid_to_neighbors


def _tv_mean(x):
    dx = torch.abs(x[:, :, 1:] - x[:, :, :-1]).mean() if x.shape[2] > 1 else torch.tensor(0.0, device=x.device)
    dy = torch.abs(x[:, 1:, :] - x[:, :-1, :]).mean() if x.shape[1] > 1 else torch.tensor(0.0, device=x.device)
    return dx + dy


def _em_update_specular_field(field, gt_image, pred_image, step, max_value, smooth_weight, sparse_weight, gray_weight, alpha_mask=None):
    residual_rgb = torch.relu(gt_image - pred_image)
    residual_luma = (
        0.299 * residual_rgb[0:1] +
        0.587 * residual_rgb[1:2] +
        0.114 * residual_rgb[2:3]
    )
    gt_max = gt_image.amax(dim=0, keepdim=True)
    gt_min = gt_image.amin(dim=0, keepdim=True)
    saturation = (gt_max - gt_min) / (gt_max + 1e-4)
    gray_gate = torch.clamp(1.0 - saturation, 0.0, 1.0)

    target = residual_luma * gray_gate
    if alpha_mask is not None:
        target = target * alpha_mask.to(dtype=target.dtype)
    target_low = F.adaptive_avg_pool2d(target.unsqueeze(0), output_size=field.shape[-2:]).squeeze(0)

    # E-step: proximal update on a nonnegative low-res additive corruption field.
    field.mul_(1.0 - step).add_(step * target_low)
    field.sub_(step * sparse_weight).clamp_(min=0.0, max=max_value)

    if smooth_weight > 0.0:
        smooth = F.avg_pool2d(field.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
        smooth_blend = min(0.5, step * smooth_weight)
        field.mul_(1.0 - smooth_blend).add_(smooth_blend * smooth)

    if gray_weight > 0.0:
        gray_damp = torch.clamp(torch.tensor(1.0 - step * gray_weight, device=field.device), min=0.5, max=1.0)
        field.mul_(gray_damp)

    field.clamp_(min=0.0, max=max_value)


def _compute_ngf_loss(pred_rgb, gt_rgb, epsilon):
    pred_luma = 0.299 * pred_rgb[0:1] + 0.587 * pred_rgb[1:2] + 0.114 * pred_rgb[2:3]
    gt_luma = 0.299 * gt_rgb[0:1] + 0.587 * gt_rgb[1:2] + 0.114 * gt_rgb[2:3]

    pred_dx = F.pad(pred_luma[:, :, 1:] - pred_luma[:, :, :-1], (0, 1, 0, 0))
    pred_dy = F.pad(pred_luma[:, 1:, :] - pred_luma[:, :-1, :], (0, 0, 0, 1))
    gt_dx = F.pad(gt_luma[:, :, 1:] - gt_luma[:, :, :-1], (0, 1, 0, 0))
    gt_dy = F.pad(gt_luma[:, 1:, :] - gt_luma[:, :-1, :], (0, 0, 0, 1))

    pred_norm2 = pred_dx * pred_dx + pred_dy * pred_dy + epsilon * epsilon
    gt_norm2 = gt_dx * gt_dx + gt_dy * gt_dy + epsilon * epsilon
    dot = pred_dx * gt_dx + pred_dy * gt_dy + epsilon * epsilon
    ngf = 1.0 - (dot * dot) / (pred_norm2 * gt_norm2)
    return ngf.mean()


def _compute_diffuse_confidence(
    pred_rgb,
    gt_rgb,
    residual_sigma,
    spec_strength,
    min_conf,
    highlight_kernel,
    cue_mode="full",
    return_components=False,
):
    gt_max = gt_rgb.amax(dim=0, keepdim=True)
    gt_min = gt_rgb.amin(dim=0, keepdim=True)
    saturation = (gt_max - gt_min) / (gt_max + 1e-4)
    luma = 0.299 * gt_rgb[0:1] + 0.587 * gt_rgb[1:2] + 0.114 * gt_rgb[2:3]

    k = max(3, int(highlight_kernel))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    local_base = F.avg_pool2d(luma.unsqueeze(0), kernel_size=k, stride=1, padding=pad).squeeze(0)
    highlight = torch.relu((luma - local_base) / (local_base + 1e-3))
    highlight = highlight / (highlight.amax().detach() + 1e-6)

    residual = torch.mean(torch.abs(pred_rgb - gt_rgb), dim=0, keepdim=True)
    sigma2 = max(1e-8, float(residual_sigma) ** 2)
    residual_conf = torch.exp(-(residual * residual) / (2.0 * sigma2))

    low_saturation = torch.clamp(1.0 - saturation, 0.0, 1.0)
    cue_mode = str(cue_mode).lower()
    if cue_mode == "residual":
        spec_penalty = torch.zeros_like(highlight)
    elif cue_mode == "residual_saturation":
        spec_penalty = low_saturation
    elif cue_mode == "residual_highlight":
        spec_penalty = highlight
    elif cue_mode == "full":
        spec_penalty = low_saturation * highlight
    else:
        raise ValueError(f"Unsupported confidence cue mode: {cue_mode}")
    confidence = residual_conf * (1.0 - float(spec_strength) * spec_penalty)
    confidence = torch.clamp(confidence, min=float(min_conf), max=1.0)
    if return_components:
        return {
            "confidence": confidence,
            "residual": residual,
            "residual_confidence": residual_conf,
            "saturation": saturation,
            "low_saturation": low_saturation,
            "highlight": highlight,
            "specular_penalty": spec_penalty,
        }
    return confidence


def _compute_soft_census_loss(pred_rgb, gt_rgb, tau, radius, weight=None):
    pred_luma = 0.299 * pred_rgb[0:1] + 0.587 * pred_rgb[1:2] + 0.114 * pred_rgb[2:3]
    gt_luma = 0.299 * gt_rgb[0:1] + 0.587 * gt_rgb[1:2] + 0.114 * gt_rgb[2:3]

    r = max(1, int(radius))
    k = 2 * r + 1
    pred_unfold = F.unfold(pred_luma.unsqueeze(0), kernel_size=k, padding=r)
    gt_unfold = F.unfold(gt_luma.unsqueeze(0), kernel_size=k, padding=r)
    center_idx = (k * k) // 2

    pred_center = pred_unfold[:, center_idx:center_idx + 1, :]
    gt_center = gt_unfold[:, center_idx:center_idx + 1, :]

    pred_desc = torch.sigmoid((pred_unfold - pred_center) / float(tau))
    gt_desc = torch.sigmoid((gt_unfold - gt_center) / float(tau))
    pred_desc = torch.cat([pred_desc[:, :center_idx, :], pred_desc[:, center_idx + 1:, :]], dim=1)
    gt_desc = torch.cat([gt_desc[:, :center_idx, :], gt_desc[:, center_idx + 1:, :]], dim=1)

    diff = torch.abs(pred_desc - gt_desc)
    if weight is None:
        return diff.mean()

    weight_flat = weight.reshape(1, 1, -1)
    return (diff * weight_flat).sum() / (weight_flat.sum() * diff.shape[1] + 1e-6)


def _compute_weighted_charbonnier_loss(pred_rgb, gt_rgb, sigma, power, weight=None):
    diff = torch.abs(pred_rgb - gt_rgb)
    charb = torch.pow(diff * diff + float(sigma) ** 2, float(power))
    if weight is None:
        return charb.mean()
    return (charb * weight).sum() / (weight.sum() * pred_rgb.shape[0] + 1e-6)


def _compute_weighted_channel_l1(diff, weight=None):
    if weight is None:
        return diff.mean()
    return (diff * weight).sum() / (weight.sum() * diff.shape[0] + 1e-6)


def _compute_log_chromaticity_map(rgb, eps):
    log_rgb = torch.log(torch.clamp(rgb, min=0.0) + float(eps))
    return log_rgb - log_rgb.mean(dim=0, keepdim=True)


def _compute_log_chromaticity_terms(pred_rgb, gt_rgb, eps, weight=None):
    pred_log_chroma = _compute_log_chromaticity_map(pred_rgb, eps)
    gt_log_chroma = _compute_log_chromaticity_map(gt_rgb, eps)

    base_loss = _compute_weighted_channel_l1(torch.abs(pred_log_chroma - gt_log_chroma), weight=weight)

    grad_x_weight = None
    grad_y_weight = None
    if weight is not None:
        grad_x_weight = 0.5 * (weight[:, :, 1:] + weight[:, :, :-1])
        grad_y_weight = 0.5 * (weight[:, 1:, :] + weight[:, :-1, :])

    pred_dx = pred_log_chroma[:, :, 1:] - pred_log_chroma[:, :, :-1]
    pred_dy = pred_log_chroma[:, 1:, :] - pred_log_chroma[:, :-1, :]
    gt_dx = gt_log_chroma[:, :, 1:] - gt_log_chroma[:, :, :-1]
    gt_dy = gt_log_chroma[:, 1:, :] - gt_log_chroma[:, :-1, :]
    grad_loss = 0.5 * (
        _compute_weighted_channel_l1(torch.abs(pred_dx - gt_dx), weight=grad_x_weight)
        + _compute_weighted_channel_l1(torch.abs(pred_dy - gt_dy), weight=grad_y_weight)
    )
    return base_loss, grad_loss


def _compute_color_ray_residual_terms(pred_rgb, gt_rgb, eps, weight=None):
    gt_norm = torch.sqrt(torch.sum(gt_rgb * gt_rgb, dim=0, keepdim=True) + float(eps) ** 2)
    ray_dir = gt_rgb / gt_norm
    residual = pred_rgb - gt_rgb
    parallel_scalar = torch.sum(residual * ray_dir, dim=0, keepdim=True)
    residual_parallel = parallel_scalar * ray_dir
    residual_orth = residual - residual_parallel
    orth_loss = _compute_weighted_channel_l1(torch.abs(residual_orth), weight=weight)
    parallel_loss = _compute_weighted_channel_l1(torch.abs(residual_parallel), weight=weight)
    return orth_loss, parallel_loss


def _build_teacher_image_map(teacher_image_dir):
    teacher_dir = str(teacher_image_dir).strip()
    if not teacher_dir:
        return {}
    teacher_dir = os.path.abspath(teacher_dir)
    if not os.path.isdir(teacher_dir):
        raise FileNotFoundError(f"Teacher image directory does not exist: {teacher_dir}")

    image_map = {}
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for file_name in sorted(os.listdir(teacher_dir)):
        stem, ext = os.path.splitext(file_name)
        if ext.lower() not in valid_exts:
            continue
        if stem in image_map:
            raise ValueError(f"Duplicate teacher image stem detected: {stem}")
        image_map[stem] = os.path.join(teacher_dir, file_name)
    if not image_map:
        raise ValueError(f"No teacher images found in directory: {teacher_dir}")
    return image_map


def _load_teacher_image_tensor(path):
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _get_teacher_image(image_name, teacher_paths, teacher_cache, target_hw, device):
    h, w = int(target_hw[0]), int(target_hw[1])
    cache_key = f"{image_name}@{h}x{w}"
    if cache_key not in teacher_cache:
        teacher_path = teacher_paths.get(str(image_name))
        if teacher_path is None:
            return None
        teacher = _load_teacher_image_tensor(teacher_path)
        if teacher.shape[1] != h or teacher.shape[2] != w:
            teacher = F.interpolate(
                teacher.unsqueeze(0),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        teacher_cache[cache_key] = teacher
    return teacher_cache[cache_key].to(device=device, dtype=torch.float32, non_blocking=True)


def _axis_name_to_index(axis_name):
    axis = str(axis_name).lower()
    mapping = {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}
    if axis == "auto":
        return None
    if axis not in mapping:
        raise ValueError(f"Unsupported symmetry axis '{axis_name}'. Use auto/x/y/z.")
    return mapping[axis]


def _reflect_points(points, axis_idx, plane_offset):
    reflected = points.clone()
    reflected[:, axis_idx] = 2.0 * float(plane_offset) - reflected[:, axis_idx]
    return reflected


def _random_subset(tensor, max_count):
    if tensor.shape[0] <= max_count:
        return tensor
    idx = torch.randperm(tensor.shape[0], device=tensor.device)[:max_count]
    return tensor[idx]


def _sample_index_subset(indices, max_count):
    if indices.shape[0] <= max_count:
        return indices
    perm = torch.randperm(indices.shape[0], device=indices.device)[:max_count]
    return indices[perm]


def _estimate_symmetry_plane(xyz, opt, scene_extent):
    axis_name = str(getattr(opt, "symmetry_axis", "auto")).lower()
    fixed_axis_idx = _axis_name_to_index(axis_name)
    candidate_cap = max(128, int(getattr(opt, "symmetry_candidate_samples", 3072)))
    xyz_sample = _random_subset(xyz.detach(), min(candidate_cap, xyz.shape[0]))
    offset_bias = float(getattr(opt, "symmetry_plane_offset", 0.0))
    if xyz_sample.shape[0] == 0:
        return 0, offset_bias, float("inf")
    if fixed_axis_idx is not None:
        plane_offset = float(torch.median(xyz_sample[:, fixed_axis_idx]).item()) + offset_bias
        return fixed_axis_idx, plane_offset, 0.0

    query_cap = max(64, int(getattr(opt, "symmetry_query_samples", 768)))
    score_norm = max(float(scene_extent), 1e-3)
    best_axis_idx = 0
    best_plane_offset = float(torch.median(xyz_sample[:, 0]).item()) + offset_bias
    best_score = float("inf")
    for axis_idx in (0, 1, 2):
        plane_offset = float(torch.median(xyz_sample[:, axis_idx]).item()) + offset_bias
        rel = xyz_sample[:, axis_idx] - plane_offset
        pos = xyz_sample[rel > 0]
        neg = xyz_sample[rel < 0]
        if pos.shape[0] < 8 or neg.shape[0] < 8:
            continue
        pos_q = _random_subset(pos, max(8, query_cap // 2))
        neg_q = _random_subset(neg, max(8, query_cap // 2))
        pos_c = _random_subset(pos, candidate_cap)
        neg_c = _random_subset(neg, candidate_cap)
        score_pos = torch.cdist(_reflect_points(pos_q, axis_idx, plane_offset), neg_c).amin(dim=1).mean()
        score_neg = torch.cdist(_reflect_points(neg_q, axis_idx, plane_offset), pos_c).amin(dim=1).mean()
        score = 0.5 * (score_pos + score_neg)
        score_value = float((score / score_norm).item())
        if score_value < best_score:
            best_score = score_value
            best_axis_idx = axis_idx
            best_plane_offset = plane_offset
    return best_axis_idx, best_plane_offset, best_score


def _compute_symmetry_half_loss(
    xyz_all,
    feat_all,
    opacity_raw_all,
    scaling_raw_all,
    source_indices,
    target_indices,
    axis_idx,
    plane_offset,
    scene_extent,
    opt,
):
    if source_indices.shape[0] < 8 or target_indices.shape[0] < 8:
        return torch.tensor(0.0, device=xyz_all.device)

    query_cap = max(8, int(getattr(opt, "symmetry_query_samples", 768)) // 2)
    candidate_cap = max(16, int(getattr(opt, "symmetry_candidate_samples", 3072)) // 2)
    source_indices = _sample_index_subset(source_indices, query_cap)
    target_indices = _sample_index_subset(target_indices, candidate_cap)

    source_xyz = xyz_all.index_select(0, source_indices)
    target_xyz = xyz_all.index_select(0, target_indices)
    source_feat = feat_all.index_select(0, source_indices)
    target_feat = feat_all.index_select(0, target_indices)
    source_opacity = torch.sigmoid(opacity_raw_all.index_select(0, source_indices))
    target_opacity = torch.sigmoid(opacity_raw_all.index_select(0, target_indices))
    source_scaling = torch.exp(scaling_raw_all.index_select(0, source_indices))
    target_scaling = torch.exp(scaling_raw_all.index_select(0, target_indices))

    reflected_xyz = _reflect_points(source_xyz, axis_idx, plane_offset)
    dist_matrix = torch.cdist(reflected_xyz, target_xyz)
    min_dist, min_idx = dist_matrix.min(dim=1)

    matched_feat = target_feat[min_idx]
    matched_opacity = target_opacity[min_idx]
    matched_scaling = target_scaling[min_idx]

    scale = max(float(scene_extent), 1e-3)
    sigma = max(1e-4, float(getattr(opt, "symmetry_match_sigma", 0.05)) * scale)
    gate = torch.exp(-((min_dist.detach() / sigma) ** 2)).unsqueeze(-1)
    pair_weight = gate * torch.sqrt(torch.clamp(source_opacity * matched_opacity, min=1e-6))
    if float(pair_weight.sum().detach().item()) <= 1e-8:
        return torch.tensor(0.0, device=source_xyz.device)

    pos_err = ((min_dist / scale) ** 2).unsqueeze(-1)
    feat_err = torch.abs(source_feat - matched_feat).mean(dim=1, keepdim=True)
    opacity_err = torch.abs(source_opacity - matched_opacity)
    scaling_err = torch.abs(source_scaling - matched_scaling).mean(dim=1, keepdim=True)

    total_err = (
        pos_err
        + float(getattr(opt, "symmetry_feature_weight", 0.5)) * feat_err
        + float(getattr(opt, "symmetry_opacity_weight", 0.1)) * opacity_err
        + float(getattr(opt, "symmetry_scaling_weight", 0.1)) * scaling_err
    )
    return (total_err * pair_weight).sum() / (pair_weight.sum() + 1e-6)


def _compute_symmetry_loss(gaussians, axis_idx, plane_offset, scene_extent, opt):
    xyz_all = gaussians.get_xyz
    if xyz_all.shape[0] < 16:
        return torch.tensor(0.0, device=xyz_all.device)

    plane_margin = 0.01 * max(float(scene_extent), 1e-3)
    rel = xyz_all[:, axis_idx] - float(plane_offset)
    pos_idx = torch.nonzero(rel > plane_margin, as_tuple=False).squeeze(1)
    neg_idx = torch.nonzero(rel < -plane_margin, as_tuple=False).squeeze(1)
    if pos_idx.shape[0] < 8 or neg_idx.shape[0] < 8:
        return torch.tensor(0.0, device=xyz_all.device)

    feat_all = gaussians._features_dc.reshape(gaussians._features_dc.shape[0], -1)
    opacity_raw_all = gaussians._opacity
    scaling_raw_all = gaussians._scaling

    pos_loss = _compute_symmetry_half_loss(
        xyz_all,
        feat_all,
        opacity_raw_all,
        scaling_raw_all,
        pos_idx,
        neg_idx,
        axis_idx,
        plane_offset,
        scene_extent,
        opt,
    )
    neg_loss = _compute_symmetry_half_loss(
        xyz_all,
        feat_all,
        opacity_raw_all,
        scaling_raw_all,
        neg_idx,
        pos_idx,
        axis_idx,
        plane_offset,
        scene_extent,
        opt,
    )
    return 0.5 * float(getattr(opt, "lambda_symmetry", 0.01)) * (pos_loss + neg_loss)


def _solve_exposure_aligned_scale(pred_rgb, gt_rgb, weight=None, min_scale=0.7, max_scale=1.4, detach_result=True, use_luma=False):
    if weight is None:
        weight_rgb = 1.0
        weight_luma = None
    else:
        weight_rgb = weight.to(dtype=pred_rgb.dtype)
        weight_luma = weight_rgb

    if use_luma:
        pred_luma = 0.299 * pred_rgb[0:1] + 0.587 * pred_rgb[1:2] + 0.114 * pred_rgb[2:3]
        gt_luma = 0.299 * gt_rgb[0:1] + 0.587 * gt_rgb[1:2] + 0.114 * gt_rgb[2:3]
        if weight_luma is None:
            numerator = (pred_luma * gt_luma).sum()
            denominator = (pred_luma * pred_luma).sum()
        else:
            numerator = (pred_luma * gt_luma * weight_luma).sum()
            denominator = (pred_luma * pred_luma * weight_luma).sum()
    else:
        numerator = (pred_rgb * gt_rgb * weight_rgb).sum()
        denominator = (pred_rgb * pred_rgb * weight_rgb).sum()
    scale = numerator / (denominator + 1e-6)
    if not torch.isfinite(scale):
        scale = torch.tensor(1.0, device=pred_rgb.device, dtype=pred_rgb.dtype)
    scale = torch.clamp(scale, min=float(min_scale), max=float(max_scale))
    return scale.detach() if detach_result else scale


def _apply_confidence_quantile_gate(confidence, base_weight, quantile, power, invert=False):
    quantile = float(quantile)
    if quantile <= 0.0:
        return base_weight

    conf_flat = confidence.reshape(-1)
    if conf_flat.numel() < 16:
        return base_weight

    quantile = max(0.05, min(0.95, quantile))
    threshold = torch.quantile(conf_flat, quantile).detach()
    if invert:
        gate = (confidence <= threshold).to(dtype=confidence.dtype)
        gated = torch.clamp(1.0 - confidence, min=0.0, max=1.0)
    else:
        gate = (confidence >= threshold).to(dtype=confidence.dtype)
        gated = torch.clamp(confidence, min=0.0, max=1.0)

    gated = torch.pow(gated + 1e-6, max(0.25, float(power)))
    quant_weight = gate * gated
    if base_weight is None:
        base = torch.ones_like(confidence)
    else:
        base = base_weight
    out = base * quant_weight
    if float(out.sum().detach().item()) <= 1e-6:
        return base
    return out


def _compute_exposure_aligned_photo_loss(pred_rgb, gt_rgb, opt, alpha_mask=None):
    ds = max(1, int(getattr(opt, "exposure_aligned_downsample", 4)))
    if ds > 1:
        pred_small = F.avg_pool2d(pred_rgb.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
        gt_small = F.avg_pool2d(gt_rgb.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
        weight = None
        if alpha_mask is not None:
            weight = F.avg_pool2d(alpha_mask.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0).to(dtype=pred_rgb.dtype)
    else:
        pred_small = pred_rgb
        gt_small = gt_rgb
        weight = alpha_mask.to(dtype=pred_rgb.dtype) if alpha_mask is not None else None

    conf_quantile = float(getattr(opt, "exposure_aligned_conf_quantile", 0.0))
    if conf_quantile > 0.0:
        ea_confidence = _compute_diffuse_confidence(
            pred_small.detach(),
            gt_small.detach(),
            residual_sigma=float(getattr(opt, "confidence_tail_residual_sigma", 0.03)),
            spec_strength=float(getattr(opt, "confidence_tail_spec_strength", 0.35)),
            min_conf=float(getattr(opt, "confidence_tail_conf_min", 0.20)),
            highlight_kernel=int(getattr(opt, "confidence_tail_highlight_kernel", 9)),
        )
        weight = _apply_confidence_quantile_gate(
            ea_confidence,
            weight,
            quantile=conf_quantile,
            power=float(getattr(opt, "exposure_aligned_conf_power", 1.0)),
            invert=False,
        )

    allow_scale_grad = bool(getattr(opt, "exposure_aligned_scale_grad", False))
    scale = _solve_exposure_aligned_scale(
        pred_small if allow_scale_grad else pred_small.detach(),
        gt_small.detach(),
        weight=weight,
        min_scale=float(getattr(opt, "exposure_aligned_min_scale", 0.7)),
        max_scale=float(getattr(opt, "exposure_aligned_max_scale", 1.4)),
        detach_result=not allow_scale_grad,
        use_luma=bool(getattr(opt, "exposure_aligned_use_luma_scale", False)),
    )
    aligned_pred = torch.clamp(pred_small * scale, 0.0, 1.0)
    aligned_l1 = _compute_weighted_charbonnier_loss(
        aligned_pred,
        gt_small,
        sigma=float(getattr(opt, "photo_charb_sigma", 0.01)),
        power=float(getattr(opt, "photo_charb_power", 0.5)),
        weight=weight,
    )
    aligned_ssim = 1.0 - ssim(aligned_pred, gt_small)
    aligned_loss = (1.0 - opt.lambda_dssim) * aligned_l1 + opt.lambda_dssim * aligned_ssim
    aligned_loss = float(getattr(opt, "lambda_exposure_aligned", 0.03)) * aligned_loss
    return aligned_loss, float(scale.item())


def _compute_confidence_focus_weight(pred_rgb, gt_rgb, opt, alpha_mask=None, beta_override=None):
    ds = max(1, int(getattr(opt, "confidence_focus_downsample", 8)))
    if ds > 1:
        pred_small = F.avg_pool2d(pred_rgb.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
        gt_small = F.avg_pool2d(gt_rgb.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
        alpha_small = None
        if alpha_mask is not None:
            alpha_small = F.avg_pool2d(alpha_mask.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0).to(dtype=pred_rgb.dtype)
    else:
        pred_small = pred_rgb
        gt_small = gt_rgb
        alpha_small = alpha_mask.to(dtype=pred_rgb.dtype) if alpha_mask is not None else None

    residual = torch.mean(torch.abs(pred_small.detach() - gt_small.detach()), dim=0, keepdim=True)
    confidence = _compute_diffuse_confidence(
        pred_small.detach(),
        gt_small.detach(),
        residual_sigma=float(getattr(opt, "confidence_focus_residual_sigma", 0.02)),
        spec_strength=float(getattr(opt, "confidence_focus_spec_strength", 0.35)),
        min_conf=float(getattr(opt, "confidence_focus_conf_min", 0.10)),
        highlight_kernel=int(getattr(opt, "confidence_focus_highlight_kernel", 9)),
    )

    intensity = gt_small.mean(dim=0, keepdim=True)
    focus_mask = (intensity >= float(getattr(opt, "confidence_focus_min_intensity", 0.05))).to(dtype=pred_rgb.dtype)
    if alpha_small is not None:
        focus_mask = focus_mask * (alpha_small > 1e-6).to(dtype=pred_rgb.dtype)

    valid = focus_mask > 0.0
    valid_count = int(valid.sum().item())
    if valid_count < 16:
        return torch.ones((1, pred_rgb.shape[1], pred_rgb.shape[2]), device=pred_rgb.device, dtype=pred_rgb.dtype), 0.0

    quantile = float(getattr(opt, "confidence_focus_quantile", 0.85))
    quantile = max(0.50, min(0.99, quantile))
    threshold = torch.quantile(residual[valid], quantile).detach()
    threshold_val = max(float(threshold.item()), 1e-4)
    temperature = max(1e-4, float(getattr(opt, "confidence_focus_temperature", 0.25)) * threshold_val)

    residual_gate = torch.sigmoid((residual - threshold) / temperature)
    focus = residual_gate * confidence * focus_mask

    focus_mean = focus[valid].mean()
    focus_mean_val = float(focus_mean.item())
    if focus_mean_val <= 1e-6:
        return torch.ones((1, pred_rgb.shape[1], pred_rgb.shape[2]), device=pred_rgb.device, dtype=pred_rgb.dtype), 0.0

    beta = float(beta_override) if beta_override is not None else float(getattr(opt, "confidence_focus_beta", 0.0))
    beta = max(0.0, min(0.95, beta))
    focus_norm = focus / (focus_mean.detach() + 1e-6)
    weight_small = (1.0 - beta) + beta * focus_norm
    weight_small = torch.clamp(weight_small, min=0.25, max=4.0)

    if ds > 1:
        weight = F.interpolate(
            weight_small.unsqueeze(0),
            size=(pred_rgb.shape[1], pred_rgb.shape[2]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    else:
        weight = weight_small

    if alpha_mask is not None:
        active_full = (alpha_mask > 1e-6)
    else:
        active_full = torch.ones_like(weight, dtype=torch.bool)
    if int(active_full.sum().item()) > 0:
        active_mean = weight[active_full].mean()
        weight = torch.where(active_full, weight / (active_mean.detach() + 1e-6), torch.ones_like(weight))
    else:
        weight = torch.ones_like(weight)

    return weight.to(dtype=pred_rgb.dtype), float(residual_gate[valid].mean().item())


def _compute_confidence_invariant_tail_loss(pred_rgb, gt_rgb, opt, alpha_mask=None, pix_weight=None):
    ds = max(1, int(getattr(opt, "confidence_tail_downsample", 8)))
    if ds > 1:
        pred_small = F.avg_pool2d(pred_rgb.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
        gt_small = F.avg_pool2d(gt_rgb.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
        alpha_small = None
        pix_small = None
        if alpha_mask is not None:
            alpha_small = F.avg_pool2d(alpha_mask.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0).to(dtype=pred_rgb.dtype)
        if pix_weight is not None:
            pix_small = F.avg_pool2d(pix_weight.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0).to(dtype=pred_rgb.dtype)
    else:
        pred_small = pred_rgb
        gt_small = gt_rgb
        alpha_small = alpha_mask.to(dtype=pred_rgb.dtype) if alpha_mask is not None else None
        pix_small = pix_weight.to(dtype=pred_rgb.dtype) if pix_weight is not None else None

    base_weight = None
    if alpha_small is not None:
        base_weight = alpha_small
    if pix_small is not None:
        base_weight = pix_small if base_weight is None else (base_weight * pix_small)

    if base_weight is None:
        weight_rgb = 1.0
    else:
        weight_rgb = base_weight

    numerator = (pred_small * gt_small * weight_rgb).sum()
    denominator = (pred_small * pred_small * weight_rgb).sum()
    scale_grad = bool(getattr(opt, "confidence_tail_scale_grad", False))
    scale = numerator / (denominator + 1e-6)
    if bool(getattr(opt, "confidence_tail_use_luma_scale", False)):
        scale = _solve_exposure_aligned_scale(
            pred_small if scale_grad else pred_small.detach(),
            gt_small.detach(),
            weight=base_weight,
            min_scale=float(getattr(opt, "confidence_tail_min_scale", 0.85)),
            max_scale=float(getattr(opt, "confidence_tail_max_scale", 1.18)),
            detach_result=not scale_grad,
            use_luma=True,
        )
    else:
        if not torch.isfinite(scale):
            scale = torch.tensor(1.0, device=pred_small.device, dtype=pred_small.dtype)
        scale = torch.clamp(
            scale,
            min=float(getattr(opt, "confidence_tail_min_scale", 0.85)),
            max=float(getattr(opt, "confidence_tail_max_scale", 1.18)),
        )

    aligned_pred = torch.clamp(pred_small * (scale if scale_grad else scale.detach()), 0.0, 1.0)
    confidence = _compute_diffuse_confidence(
        aligned_pred.detach(),
        gt_small.detach(),
        residual_sigma=float(getattr(opt, "confidence_tail_residual_sigma", 0.03)),
        spec_strength=float(getattr(opt, "confidence_tail_spec_strength", 0.35)),
        min_conf=float(getattr(opt, "confidence_tail_conf_min", 0.20)),
        highlight_kernel=int(getattr(opt, "confidence_tail_highlight_kernel", 9)),
        cue_mode=str(getattr(opt, "confidence_tail_cue_mode", "full")),
    )

    reliable_weight = confidence if base_weight is None else (confidence * base_weight)
    photo_loss = float(getattr(opt, "lambda_confidence_tail_photo", 0.015)) * _compute_weighted_charbonnier_loss(
        aligned_pred,
        gt_small,
        sigma=float(getattr(opt, "photo_charb_sigma", 0.01)),
        power=float(getattr(opt, "photo_charb_power", 0.5)),
        weight=reliable_weight,
    )

    pred_sum = aligned_pred.sum(dim=0, keepdim=True).clamp_min(1e-3)
    gt_sum = gt_small.sum(dim=0, keepdim=True).clamp_min(1e-3)
    pred_chroma = aligned_pred / pred_sum
    gt_chroma = gt_small / gt_sum
    intensity_mask = (gt_sum / 3.0 >= float(getattr(opt, "confidence_tail_min_intensity", 0.05))).to(dtype=pred_small.dtype)
    chroma_weight = (1.0 - confidence) * intensity_mask
    if base_weight is not None:
        chroma_weight = chroma_weight * base_weight

    conf_quantile = float(getattr(opt, "confidence_tail_conf_quantile", 0.0))
    if conf_quantile > 0.0:
        reliable_weight = _apply_confidence_quantile_gate(
            confidence,
            reliable_weight,
            quantile=conf_quantile,
            power=float(getattr(opt, "confidence_tail_reliable_power", 1.0)),
            invert=False,
        )
        chroma_weight = _apply_confidence_quantile_gate(
            confidence,
            chroma_weight,
            quantile=conf_quantile,
            power=float(getattr(opt, "confidence_tail_risky_power", 1.0)),
            invert=True,
        )

    photo_loss = float(getattr(opt, "lambda_confidence_tail_photo", 0.015)) * _compute_weighted_charbonnier_loss(
        aligned_pred,
        gt_small,
        sigma=float(getattr(opt, "photo_charb_sigma", 0.01)),
        power=float(getattr(opt, "photo_charb_power", 0.5)),
        weight=reliable_weight,
    )
    chroma_loss = float(getattr(opt, "lambda_confidence_tail_chroma", 0.006)) * _compute_weighted_channel_l1(
        torch.abs(pred_chroma - gt_chroma),
        weight=chroma_weight,
    )

    scale_loss = float(getattr(opt, "lambda_confidence_tail_scale", 0.001)) * torch.square(torch.log(scale + 1e-6))
    total_loss = photo_loss + chroma_loss + scale_loss
    return {
        "total": total_loss,
        "photo": photo_loss,
        "chroma": chroma_loss,
        "scale_reg": scale_loss,
        "scale": float(scale.detach().item()),
        "conf_mean": float(confidence.mean().item()),
        "inv_mean": float(chroma_weight.mean().item()),
    }


def _compute_pde_heuristic_conductance(image_rgb, spec_strength, flat_strength, alpha_mask=None):
    luma = 0.299 * image_rgb[0:1] + 0.587 * image_rgb[1:2] + 0.114 * image_rgb[2:3]
    dx = F.pad(luma[:, :, 1:] - luma[:, :, :-1], (0, 1, 0, 0))
    dy = F.pad(luma[:, 1:, :] - luma[:, :-1, :], (0, 0, 0, 1))
    grad_mag = torch.sqrt(dx * dx + dy * dy + 1e-8)
    grad_mag = grad_mag / (grad_mag.amax().detach() + 1e-6)

    rgb_max = image_rgb.amax(dim=0, keepdim=True)
    rgb_min = image_rgb.amin(dim=0, keepdim=True)
    saturation = (rgb_max - rgb_min) / (rgb_max + 1e-4)

    local_base = F.avg_pool2d(luma.unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze(0)
    highlight = torch.relu((luma - local_base) / (local_base + 1e-3))
    highlight = highlight / (highlight.amax().detach() + 1e-6)

    flat_region = torch.clamp(1.0 - grad_mag, min=0.0, max=1.0)
    spec_region = highlight * torch.clamp(1.0 - saturation, min=0.0, max=1.0)
    conductance = 0.15 + float(flat_strength) * flat_region + float(spec_strength) * spec_region
    if alpha_mask is not None:
        conductance = alpha_mask * conductance + (1.0 - alpha_mask) * 0.05
    return torch.clamp(conductance, min=0.05, max=0.95)


def _solve_screened_diffusion(image_rgb, conductance, source_rgb, num_steps, step_size, screen_weight):
    u = image_rgb
    screen = max(0.0, float(screen_weight))
    dt = max(1e-4, float(step_size))
    steps = max(1, int(num_steps))
    for _ in range(steps):
        grad_x = u[:, :, 1:] - u[:, :, :-1]
        grad_y = u[:, 1:, :] - u[:, :-1, :]
        cond_x = 0.5 * (conductance[:, :, 1:] + conductance[:, :, :-1])
        cond_y = 0.5 * (conductance[:, 1:, :] + conductance[:, :-1, :])
        flux_x = cond_x * grad_x
        flux_y = cond_y * grad_y

        div = torch.zeros_like(u)
        div[:, :, :-1] += flux_x
        div[:, :, 1:] -= flux_x
        div[:, :-1, :] += flux_y
        div[:, 1:, :] -= flux_y
        u = (u + dt * div + dt * screen * source_rgb) / (1.0 + dt * screen)
    return torch.clamp(u, 0.0, 1.0)


def _compute_pde_diffuse_terms(pred_rgb, gt_rgb, gaussians, opt, alpha_mask=None):
    device = pred_rgb.device
    zero = torch.tensor(0.0, device=device)
    ds = max(1, int(getattr(opt, "pde_downsample", 4)))
    if ds > 1:
        pred_small = F.avg_pool2d(pred_rgb.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
        gt_small = F.avg_pool2d(gt_rgb.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
        alpha_small = None
        if alpha_mask is not None:
            alpha_small = F.avg_pool2d(alpha_mask.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0).to(dtype=pred_rgb.dtype)
    else:
        pred_small = pred_rgb
        gt_small = gt_rgb
        alpha_small = alpha_mask.to(dtype=pred_rgb.dtype) if alpha_mask is not None else None

    spec_strength = float(getattr(opt, "pde_spec_strength", 0.35))
    flat_strength = float(getattr(opt, "pde_flat_strength", 0.35))
    pred_heur = _compute_pde_heuristic_conductance(
        pred_small.detach(),
        spec_strength=spec_strength,
        flat_strength=flat_strength,
        alpha_mask=alpha_small,
    )
    gt_cond = _compute_pde_heuristic_conductance(
        gt_small.detach(),
        spec_strength=spec_strength,
        flat_strength=flat_strength,
        alpha_mask=alpha_small,
    )

    if hasattr(gaussians, "pde_network") and gaussians.pde_network is not None:
        cond_delta = gaussians.pde_network(pred_small.detach().unsqueeze(0)).squeeze(0)
    else:
        cond_delta = torch.zeros_like(pred_heur)
    pred_cond = torch.clamp(pred_heur + cond_delta, min=0.05, max=0.95)

    blur_k = max(1, int(getattr(opt, "pde_source_kernel", 5)))
    if blur_k % 2 == 0:
        blur_k += 1
    if blur_k > 1:
        pred_source = F.avg_pool2d(pred_small.unsqueeze(0), kernel_size=blur_k, stride=1, padding=blur_k // 2).squeeze(0)
        gt_source = F.avg_pool2d(gt_small.unsqueeze(0), kernel_size=blur_k, stride=1, padding=blur_k // 2).squeeze(0)
    else:
        pred_source = pred_small
        gt_source = gt_small

    pred_diffuse = _solve_screened_diffusion(
        pred_small,
        pred_cond,
        pred_source,
        num_steps=int(getattr(opt, "pde_steps", 6)),
        step_size=float(getattr(opt, "pde_dt", 0.20)),
        screen_weight=float(getattr(opt, "pde_screen", 1.0)),
    )
    with torch.no_grad():
        gt_diffuse = _solve_screened_diffusion(
            gt_small,
            gt_cond,
            gt_source,
            num_steps=int(getattr(opt, "pde_steps", 6)),
            step_size=float(getattr(opt, "pde_dt", 0.20)),
            screen_weight=float(getattr(opt, "pde_screen", 1.0)),
        )

    weight = alpha_small if alpha_small is not None else None
    base_loss = float(getattr(opt, "lambda_pde", 0.04)) * _compute_weighted_charbonnier_loss(
        pred_diffuse,
        gt_diffuse,
        sigma=float(getattr(opt, "photo_charb_sigma", 0.01)),
        power=float(getattr(opt, "photo_charb_power", 0.5)),
        weight=weight,
    )

    grad_loss = zero
    lambda_pde_grad = float(getattr(opt, "lambda_pde_grad", 0.02))
    if lambda_pde_grad > 0.0:
        pred_dx = pred_diffuse[:, :, 1:] - pred_diffuse[:, :, :-1]
        pred_dy = pred_diffuse[:, 1:, :] - pred_diffuse[:, :-1, :]
        gt_dx = gt_diffuse[:, :, 1:] - gt_diffuse[:, :, :-1]
        gt_dy = gt_diffuse[:, 1:, :] - gt_diffuse[:, :-1, :]
        grad_loss = lambda_pde_grad * 0.5 * (
            torch.abs(pred_dx - gt_dx).mean() +
            torch.abs(pred_dy - gt_dy).mean()
        )

    prior_loss = zero
    lambda_prior = float(getattr(opt, "lambda_pde_prior", 0.01))
    if lambda_prior > 0.0:
        prior_loss = lambda_prior * torch.mean((pred_cond - pred_heur.detach()) ** 2)

    return {
        "base": base_loss,
        "grad": grad_loss,
        "prior": prior_loss,
        "total": base_loss + grad_loss + prior_loss,
        "cond_mean": pred_cond.mean().detach(),
        "delta_mean": cond_delta.abs().mean().detach(),
    }


def _compute_dichromatic_confidence(pred_rgb, gt_rgb, residual_sigma, highlight_kernel):
    gt_max = gt_rgb.amax(dim=0, keepdim=True)
    gt_min = gt_rgb.amin(dim=0, keepdim=True)
    saturation = (gt_max - gt_min) / (gt_max + 1e-4)
    luma = 0.299 * gt_rgb[0:1] + 0.587 * gt_rgb[1:2] + 0.114 * gt_rgb[2:3]

    k = max(3, int(highlight_kernel))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    local_base = F.avg_pool2d(luma.unsqueeze(0), kernel_size=k, stride=1, padding=pad).squeeze(0)
    highlight = torch.relu((luma - local_base) / (local_base + 1e-3))
    highlight = highlight / (highlight.amax().detach() + 1e-6)

    residual = torch.mean(torch.abs(pred_rgb - gt_rgb), dim=0, keepdim=True)
    sigma = max(1e-6, float(residual_sigma))
    residual_gate = residual / (residual + sigma)
    return torch.clamp((1.0 - saturation) * highlight * residual_gate, min=0.0, max=1.0)


def _sample_world_points_from_depth(view_cam, xs, ys, depth_samples):
    fx = float(fov2focal(view_cam.FoVx, view_cam.image_width))
    fy = float(fov2focal(view_cam.FoVy, view_cam.image_height))
    cx = (float(view_cam.image_width) - 1.0) * 0.5
    cy = (float(view_cam.image_height) - 1.0) * 0.5

    z = depth_samples
    x = (xs.float() - cx) * z / fx
    y = (ys.float() - cy) * z / fy
    pts_cam = torch.stack((x, y, z), dim=1)

    c2w = torch.inverse(view_cam.world_view_transform.T.float())
    rot = c2w[:3, :3]
    trans = c2w[:3, 3]
    pts_world = pts_cam @ rot.T + trans
    return pts_world


def _project_world_to_image(view_cam, points_world):
    fx = float(fov2focal(view_cam.FoVx, view_cam.image_width))
    fy = float(fov2focal(view_cam.FoVy, view_cam.image_height))
    cx = (float(view_cam.image_width) - 1.0) * 0.5
    cy = (float(view_cam.image_height) - 1.0) * 0.5

    ones = torch.ones((points_world.shape[0], 1), dtype=points_world.dtype, device=points_world.device)
    points_world_h = torch.cat([points_world, ones], dim=1)
    w2c = view_cam.world_view_transform.T.float()
    points_cam = points_world_h @ w2c
    z = points_cam[:, 2]
    u = fx * (points_cam[:, 0] / (z + 1e-8)) + cx
    v = fy * (points_cam[:, 1] / (z + 1e-8)) + cy
    return u, v, z


def _compute_mvpc_loss(
    viewpoint_cam,
    pred_image,
    surf_depth,
    train_cam_by_uid,
    neighbors_by_uid,
    gaussians,
    pipe,
    background,
    iteration,
    render_fn,
    opt,
):
    device = pred_image.device
    zero = torch.tensor(0.0, device=device)
    zero_terms = {"photo": zero, "depth": zero, "cycle": zero, "total": zero}
    neighbor_uids = neighbors_by_uid.get(viewpoint_cam.uid, [])
    if len(neighbor_uids) == 0:
        return zero_terms

    min_depth = float(getattr(opt, "mvpc_min_depth", 1e-4))
    with torch.no_grad():
        valid_mask = torch.isfinite(surf_depth[0]) & (surf_depth[0] > min_depth)
        if viewpoint_cam.gt_alpha_mask is not None:
            valid_mask = valid_mask & (viewpoint_cam.gt_alpha_mask[0] > 0.5)
        ys, xs = torch.where(valid_mask)
        if ys.numel() < 32:
            return zero_terms
        num_samples = max(32, int(getattr(opt, "mvpc_num_samples", 4096)))
        take = min(num_samples, ys.numel())
        sample_perm = torch.randperm(ys.numel(), device=device)[:take]
        ys = ys[sample_perm]
        xs = xs[sample_perm]

        views_per_iter = max(1, int(getattr(opt, "mvpc_views_per_iter", 1)))
        use_n = min(views_per_iter, len(neighbor_uids))
        neighbor_perm = torch.randperm(len(neighbor_uids), device=device)[:use_n].tolist()
        selected_neighbor_uids = [neighbor_uids[i] for i in neighbor_perm]

    depth_samples = surf_depth[0, ys, xs]
    points_world = _sample_world_points_from_depth(viewpoint_cam, xs, ys, depth_samples)
    src_rgb = pred_image[:, ys, xs]

    photo_losses = []
    depth_losses = []
    cycle_losses = []
    use_depth_gate = bool(getattr(opt, "mvpc_use_depth_gate", True))
    depth_abs_thresh = float(getattr(opt, "mvpc_depth_abs_thresh", 0.02))
    depth_rel_thresh = float(getattr(opt, "mvpc_depth_rel_thresh", 0.05))

    for neighbor_uid in selected_neighbor_uids:
        ref_cam = train_cam_by_uid.get(neighbor_uid, None)
        if ref_cam is None:
            continue

        ref_image = ref_cam.original_image.cuda()
        with torch.no_grad():
            ref_render_pkg = render_fn(ref_cam, gaussians, pipe, background, iteration=iteration)
            ref_depth_map = ref_render_pkg["surf_depth"]

        u, v, z = _project_world_to_image(ref_cam, points_world)
        in_front = z > min_depth
        in_bounds = (u >= 0.0) & (u <= (ref_cam.image_width - 1.0)) & (v >= 0.0) & (v <= (ref_cam.image_height - 1.0))
        valid = in_front & in_bounds
        if valid.sum() < 32:
            continue

        u_valid = u[valid]
        v_valid = v[valid]
        z_valid = z[valid]
        src_valid = src_rgb[:, valid]

        grid_x = 2.0 * (u_valid / max(1.0, float(ref_cam.image_width - 1))) - 1.0
        grid_y = 2.0 * (v_valid / max(1.0, float(ref_cam.image_height - 1))) - 1.0
        sample_grid = torch.stack([grid_x, grid_y], dim=-1).view(1, -1, 1, 2)

        ref_samples = F.grid_sample(
            ref_image.unsqueeze(0),
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0).squeeze(-1)
        ref_depth_samples = F.grid_sample(
            ref_depth_map.unsqueeze(0),
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(0).squeeze(-1).squeeze(0)

        depth_valid = torch.isfinite(ref_depth_samples) & (ref_depth_samples > min_depth)
        if use_depth_gate:
            depth_delta = torch.abs(z_valid - ref_depth_samples)
            depth_thr = depth_abs_thresh + depth_rel_thresh * ref_depth_samples
            depth_gate = depth_valid & (depth_delta <= depth_thr)
        else:
            depth_gate = depth_valid
        if depth_gate.sum() < 16:
            continue

        src_gate = src_valid[:, depth_gate]
        ref_gate = ref_samples[:, depth_gate]
        z_gate = z_valid[depth_gate]
        ref_depth_gate = ref_depth_samples[depth_gate]
        u_gate = u_valid[depth_gate]
        v_gate = v_valid[depth_gate]

        photo_losses.append(torch.sqrt((src_gate - ref_gate) ** 2 + 1e-6).mean())
        depth_losses.append(torch.abs(z_gate - ref_depth_gate).mean())

        ref_world = _sample_world_points_from_depth(ref_cam, u_gate, v_gate, ref_depth_gate)
        u_back, v_back, z_back = _project_world_to_image(viewpoint_cam, ref_world)
        cyc_valid = torch.isfinite(u_back) & torch.isfinite(v_back) & (z_back > min_depth)
        if cyc_valid.sum() > 8:
            x0 = xs[valid][depth_gate].float()
            y0 = ys[valid][depth_gate].float()
            cyc_err = torch.sqrt((u_back[cyc_valid] - x0[cyc_valid]) ** 2 + (v_back[cyc_valid] - y0[cyc_valid]) ** 2 + 1e-6)
            norm = float(max(viewpoint_cam.image_width, viewpoint_cam.image_height))
            cycle_losses.append((cyc_err / max(1.0, norm)).mean())

    if len(photo_losses) == 0:
        return zero_terms

    photo_term = float(getattr(opt, "lambda_mvpc", 0.03)) * torch.stack(photo_losses).mean()
    depth_term = zero if len(depth_losses) == 0 else float(getattr(opt, "lambda_mvpc_depth", 0.01)) * torch.stack(depth_losses).mean()
    cycle_term = zero if len(cycle_losses) == 0 else float(getattr(opt, "lambda_mvpc_cycle", 0.01)) * torch.stack(cycle_losses).mean()
    total_term = photo_term + depth_term + cycle_term
    return {"photo": photo_term, "depth": depth_term, "cycle": cycle_term, "total": total_term}

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, resume_iteration=0):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    load_iter = None
    if resume_iteration is not None and int(resume_iteration) != 0:
        load_iter = int(resume_iteration)
    scene = Scene(dataset, gaussians, load_iteration=load_iter)
    if getattr(scene, "loaded_iter", None):
        first_iter = int(scene.loaded_iter)

    if hasattr(dataset, 'mlp_hidden_dim'):
        opt.mlp_hidden_dim = dataset.mlp_hidden_dim
    if hasattr(dataset, 'use_neural_color'):
        opt.use_neural_color = dataset.use_neural_color
    if hasattr(dataset, 'use_appearance'):
        opt.use_appearance = dataset.use_appearance
    if hasattr(dataset, 'use_gated_residual'):
        opt.use_gated_residual = dataset.use_gated_residual
    if hasattr(dataset, 'use_reflection_color'):
        opt.use_reflection_color = dataset.use_reflection_color
    if hasattr(dataset, 'use_fresnel_spec'):
        opt.use_fresnel_spec = dataset.use_fresnel_spec
    if hasattr(dataset, 'use_reflection_aware'):
        opt.use_reflection_aware = dataset.use_reflection_aware
    if hasattr(dataset, 'phys_specular_mono'):
        opt.phys_specular_mono = dataset.phys_specular_mono
    if hasattr(dataset, 'use_dichromatic_reflection'):
        opt.use_dichromatic_reflection = dataset.use_dichromatic_reflection
    if hasattr(dataset, 'dichromatic_bases'):
        opt.dichromatic_bases = dataset.dichromatic_bases
    if hasattr(dataset, 'use_view_specular_head'):
        opt.use_view_specular_head = dataset.use_view_specular_head
    if hasattr(dataset, 'view_specular_hidden_dim'):
        opt.view_specular_hidden_dim = dataset.view_specular_hidden_dim
    if hasattr(dataset, 'view_specular_start_iter'):
        opt.view_specular_start_iter = dataset.view_specular_start_iter
    if hasattr(dataset, 'view_specular_lr'):
        opt.view_specular_lr = dataset.view_specular_lr
    if hasattr(dataset, 'view_specular_bias_init'):
        opt.view_specular_bias_init = dataset.view_specular_bias_init
    if hasattr(dataset, 'view_specular_scale_init'):
        opt.view_specular_scale_init = dataset.view_specular_scale_init
    if hasattr(dataset, 'view_specular_use_reflection'):
        opt.view_specular_use_reflection = dataset.view_specular_use_reflection
    if hasattr(dataset, 'view_specular_dual_direction'):
        opt.view_specular_dual_direction = dataset.view_specular_dual_direction
    if hasattr(dataset, 'view_specular_reflection_mix'):
        opt.view_specular_reflection_mix = dataset.view_specular_reflection_mix
    if hasattr(dataset, 'view_specular_fresnel_weight'):
        opt.view_specular_fresnel_weight = dataset.view_specular_fresnel_weight
    if hasattr(dataset, 'view_specular_fresnel_power'):
        opt.view_specular_fresnel_power = dataset.view_specular_fresnel_power
    if hasattr(dataset, 'use_sg_env'):
        opt.use_sg_env = dataset.use_sg_env
    if hasattr(dataset, 'use_sg_roughness'):
        opt.use_sg_roughness = dataset.use_sg_roughness
    if hasattr(dataset, 'sg_env_bases'):
        opt.sg_env_bases = dataset.sg_env_bases
    if hasattr(dataset, 'reflection_lowfreq'):
        opt.reflection_lowfreq = dataset.reflection_lowfreq
    if hasattr(dataset, 'view_independent_color'):
        opt.view_independent_color = dataset.view_independent_color
    if hasattr(dataset, 'use_material_sg'):
        opt.use_material_sg = dataset.use_material_sg
    if hasattr(dataset, 'use_camera_exposure'):
        opt.use_camera_exposure = dataset.use_camera_exposure
    if hasattr(dataset, 'use_refinement'):
        opt.use_refinement = dataset.use_refinement
    if hasattr(dataset, 'use_neural_pde'):
        opt.use_neural_pde = dataset.use_neural_pde
    # Initialize appearance embeddings ONLY if requested (e.g. via a flag or if we are running the appearance experiment)
    # Since we don't have a specific flag in opt for appearance, we can infer it or add one.
    # But wait, I added 'use_neural_color' to opt, but not 'use_appearance'.
    # Let's check if we are running the appearance experiment by checking if lambda_dist is 0 AND lambda_depth is small?
    # No, that's risky.
    # Initialize appearance embeddings if requested
    if hasattr(opt, 'use_appearance') and opt.use_appearance:
        max_uid = 0
        if scene.getTrainCameras():
            max_uid = max(max_uid, max([c.uid for c in scene.getTrainCameras()]))
        if scene.getTestCameras():
            max_uid = max(max_uid, max([c.uid for c in scene.getTestCameras()]))
        
        gaussians.set_appearance(max_uid + 1)

    if hasattr(opt, 'use_camera_exposure') and opt.use_camera_exposure:
        max_uid = 0
        if scene.getTrainCameras():
            max_uid = max(max_uid, max([c.uid for c in scene.getTrainCameras()]))
        if scene.getTestCameras():
            max_uid = max(max_uid, max([c.uid for c in scene.getTestCameras()]))
        gaussians.set_camera_exposure(max_uid + 1)
    
    # Let's add a hack: only enable appearance if we are NOT running Baseline or Best.
    # Actually, the cleanest way is to add a flag. But I can't easily modify arguments/__init__.py again without risking conflicts.
    
    # Let's just disable it by default unless we are sure.
    # Or better: check if 'appearance' is in the optimizer param groups? No, that happens in training_setup.
    
    # Let's just remove the unconditional initialization.
    # If the user wants appearance, they should have passed a flag.
    # Since I didn't add a flag for appearance, I should probably remove this block to restore original behavior for now.
    # This will fix the regression in Ours_Best.
    
    # max_uid = 0
    # if scene.getTrainCameras():
    #     max_uid = max(max_uid, max([c.uid for c in scene.getTrainCameras()]))
    # if scene.getTestCameras():
    #     max_uid = max(max_uid, max([c.uid for c in scene.getTestCameras()]))
    
    # gaussians.set_appearance(max_uid + 1)
    
    gaussians.training_setup(opt)
    gaussians.late_start_until = 15000 if bool(getattr(opt, "late_start", False)) else 0
    gaussians.refinement_start_iter = int(getattr(opt, "refinement_start_iter", 18000)) if bool(getattr(opt, "use_refinement", False)) else 0
    gaussians.refinement_warmup_iters = int(getattr(opt, "refinement_warmup_iters", 4000)) if bool(getattr(opt, "use_refinement", False)) else 0
    gaussians.refinement_downsample = max(1, int(getattr(opt, "refinement_downsample", 4))) if bool(getattr(opt, "use_refinement", False)) else 1
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    # Freeze Gaussians if requested (for refinement stage)
    if hasattr(opt, 'freeze_gaussians') and opt.freeze_gaussians:
        print("Freezing Gaussian parameters for refinement...")
        for param in gaussians.optimizer.param_groups:
            if param["name"] in ["xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"]:
                param["lr"] = 0.0

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0
    ema_gate_for_log = 0.0
    ema_res_l2_for_log = 0.0
    ema_spec_chroma_for_log = 0.0
    ema_spec_sparse_for_log = 0.0
    ema_phys_for_log = 0.0
    ema_mvpc_for_log = 0.0
    ema_mvpc_photo_for_log = 0.0
    ema_mvpc_depth_for_log = 0.0
    ema_mvpc_cycle_for_log = 0.0
    ema_igr_for_log = 0.0
    ema_sobolev_for_log = 0.0
    ema_quad_for_log = 0.0
    ema_manifold_for_log = 0.0
    ema_chroma_for_log = 0.0
    ema_color_ray_for_log = 0.0
    ema_color_ray_parallel_for_log = 0.0
    ema_log_chroma_for_log = 0.0
    ema_log_chroma_grad_for_log = 0.0
    ema_specfield_for_log = 0.0
    ema_ngf_for_log = 0.0
    ema_ordinal_for_log = 0.0
    ema_retinex_for_log = 0.0
    ema_pde_for_log = 0.0
    ema_exposure_aligned_for_log = 0.0
    ema_confidence_tail_for_log = 0.0
    confidence_tail_alpha_for_log = 0.0
    ema_symmetry_for_log = 0.0
    ema_teacher_for_log = 0.0
    ema_sg_roughness_reg_for_log = 0.0

    train_cams = scene.getTrainCameras()
    train_cam_by_uid = {cam.uid: cam for cam in train_cams}
    mvpc_neighbors_by_uid = _build_camera_neighbors(train_cams, int(getattr(opt, "mvpc_neighbor_topk", 4))) if bool(getattr(opt, "use_mvpc", False)) else {}
    symmetry_enabled = bool(getattr(opt, "use_symmetry_loss", False)) and float(getattr(opt, "lambda_symmetry", 0.0)) > 0.0
    teacher_enabled = bool(getattr(opt, "use_teacher_photo", False)) and float(getattr(opt, "lambda_teacher", 0.0)) > 0.0
    symmetry_axis_idx = None
    symmetry_plane_offset = None
    symmetry_plane_score = None
    teacher_image_paths = {}
    teacher_image_cache = {}
    if teacher_enabled:
        teacher_image_paths = _build_teacher_image_map(getattr(opt, "teacher_image_dir", ""))
        missing_teacher = sorted({cam.image_name for cam in train_cams if cam.image_name not in teacher_image_paths})
        if missing_teacher:
            preview = ", ".join(missing_teacher[:5])
            raise ValueError(
                f"Teacher image directory is missing {len(missing_teacher)} training views. Examples: {preview}"
            )
        print(f"[TEACHER] Loaded {len(teacher_image_paths)} teacher images from {os.path.abspath(str(getattr(opt, 'teacher_image_dir', '')))}")
    em_specular_field_maps = {}
    if bool(getattr(opt, "use_em_specular_field", False)):
        em_spec_ds = max(1, int(getattr(opt, "em_specular_downsample", 16)))
        for cam in train_cams:
            ch, h, w = cam.original_image.shape
            hh = max(1, (h + em_spec_ds - 1) // em_spec_ds)
            ww = max(1, (w + em_spec_ds - 1) // em_spec_ds)
            em_specular_field_maps[str(cam.uid)] = torch.zeros((1, hh, ww), device="cuda", dtype=torch.float32)
    ordinal_confidence_maps = {}
    if bool(getattr(opt, "use_ordinal_consensus", False)):
        ord_ds = max(1, int(getattr(opt, "ordinal_downsample", 4)))
        for cam in train_cams:
            ch, h, w = cam.original_image.shape
            hh = max(1, (h + ord_ds - 1) // ord_ds)
            ww = max(1, (w + ord_ds - 1) // ord_ds)
            ordinal_confidence_maps[str(cam.uid)] = torch.ones((1, hh, ww), device="cuda", dtype=torch.float32)
    specular_field_maps = {}
    if bool(getattr(opt, "use_specular_field", False)):
        spec_ds = max(1, int(getattr(opt, "specular_field_downsample", 16)))
        spec_init_bias = float(getattr(opt, "specular_field_init_bias", -7.0))
        spec_params = []
        for cam in train_cams:
            ch, h, w = cam.original_image.shape
            hh = max(1, (h + spec_ds - 1) // spec_ds)
            ww = max(1, (w + spec_ds - 1) // spec_ds)
            spec_param = torch.nn.Parameter(
                torch.full((1, hh, ww), spec_init_bias, device="cuda", dtype=torch.float32)
            )
            specular_field_maps[str(cam.uid)] = spec_param
            spec_params.append(spec_param)
        if spec_params:
            gaussians.optimizer.add_param_group({
                "params": spec_params,
                "lr": float(getattr(opt, "specular_field_lr", 0.01)),
                "name": "specular_field",
            })

    exp_flags = {
        "reflective_loss": bool(getattr(opt, "use_reflective_loss", False)),
        "piml_reflective": bool(getattr(opt, "use_piml_reflective", False)),
        "mvpc": bool(getattr(opt, "use_mvpc", False)),
        "em_specular_field": bool(getattr(opt, "use_em_specular_field", False)),
        "ordinal_consensus": bool(getattr(opt, "use_ordinal_consensus", False)),
        "retinex_consensus": bool(getattr(opt, "use_retinex_consensus", False)),
        "dichromatic_projection": bool(getattr(opt, "use_dichromatic_projection", False)),
        "sg_env": bool(getattr(opt, "use_sg_env", False)),
        "material_sg": bool(getattr(opt, "use_material_sg", False)),
        "camera_exposure": bool(getattr(opt, "use_camera_exposure", False)),
        "dichromatic_reflection": bool(getattr(opt, "use_dichromatic_reflection", False)),
        "view_specular_head": bool(getattr(opt, "use_view_specular_head", False)),
        "reflection_specular_head": bool(getattr(opt, "view_specular_use_reflection", False)),
        "dual_direction_specular_head": bool(getattr(opt, "view_specular_dual_direction", False)),
        "deferred_refinement": bool(getattr(opt, "use_refinement", False)),
        "neural_pde": bool(getattr(opt, "use_neural_pde", False)),
        "specular_field": bool(getattr(opt, "use_specular_field", False)),
        "ngf_photo": bool(getattr(opt, "use_ngf_photo", False)) and float(getattr(opt, "lambda_ngf", 0.0)) > 0.0,
        "color_ray_loss": bool(getattr(opt, "use_color_ray_loss", False)) and (
            float(getattr(opt, "lambda_color_ray_orth", 0.0)) > 0.0
            or float(getattr(opt, "lambda_color_ray_parallel", 0.0)) > 0.0
        ),
        "log_chromaticity": bool(getattr(opt, "use_log_chromaticity_loss", False)) and (
            float(getattr(opt, "lambda_log_chromaticity", 0.0)) > 0.0
            or float(getattr(opt, "lambda_log_chroma_grad", 0.0)) > 0.0
        ),
        "exposure_aligned_photo": bool(getattr(opt, "use_exposure_aligned_photo", False)) and float(getattr(opt, "lambda_exposure_aligned", 0.0)) > 0.0,
        "confidence_invariant_tail": bool(getattr(opt, "use_confidence_invariant_tail", False)) and (
            float(getattr(opt, "lambda_confidence_tail_photo", 0.0)) > 0.0
            or float(getattr(opt, "lambda_confidence_tail_chroma", 0.0)) > 0.0
        ),
        "symmetry": symmetry_enabled,
        "teacher_photo": teacher_enabled,
        "sg_roughness": bool(getattr(opt, "use_sg_env", False)) and bool(getattr(opt, "use_sg_roughness", False)),
        "gate_sparse": float(getattr(opt, "lambda_gate_sparsity", 0.0)) > 0.0,
        "residual_l2": float(getattr(opt, "lambda_residual_l2", 0.0)) > 0.0,
        "point_budget": int(getattr(opt, "max_points_budget", 0)) > 0,
        "growth_cap": int(getattr(opt, "max_new_points_per_densify", 0)) > 0,
    }
    active_exp = [k for k, v in exp_flags.items() if v]
    if active_exp:
        print(f"[EXPERIMENT MODE] Active modules: {', '.join(active_exp)}")
    else:
        print("[BASELINE SAFE MODE] No experimental modules are active.")

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    progress_log_interval = max(1, int(getattr(opt, "progress_log_interval", 3000)))
    last_progress_update_iter = first_iter
    strict_two_stage = hasattr(opt, 'strict_two_stage') and opt.strict_two_stage
    paper_clean_mode = hasattr(opt, 'paper_clean_mode') and opt.paper_clean_mode
    late_color_applied = False
    refine_start_iter = int(getattr(opt, 'refine_start_iter', 18000))
    stage2_started = first_iter >= refine_start_iter if strict_two_stage else False
    effective_densify_until = min(opt.densify_until_iter, refine_start_iter) if strict_two_stage else opt.densify_until_iter
    debug_interval = int(getattr(opt, "debug_snapshot_interval", 3000))
    debug_log_f = None
    if debug_interval > 0:
        debug_log_path = os.path.join(dataset.model_path, str(getattr(opt, "debug_snapshot_file", "iter_debug_log.txt")))
        debug_log_f = open(debug_log_path, "a", encoding="utf-8")
        debug_log_f.write(
            f"\n=== Training Debug Start {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
            f"(from iter {first_iter + 1} to {opt.iterations}, interval={debug_interval}) ===\n"
        )
        debug_log_f.flush()
    quad_base_lr = float(getattr(opt, "quad_lr", 0.002)) if bool(getattr(opt, "use_quad", False)) else 0.0
    quad_start_iter = int(getattr(opt, "quad_start_iter", 0))
    camera_exposure_base_lr = float(getattr(opt, "camera_exposure_lr", 0.001)) if bool(getattr(opt, "use_camera_exposure", False)) else 0.0
    camera_exposure_start_iter = int(getattr(opt, "camera_exposure_start_iter", 0))
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):        

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Warm-start quadratic parameters: keep frozen before quad_start_iter.
        if bool(getattr(opt, "use_quad", False)):
            for group in gaussians.optimizer.param_groups:
                if group["name"] == "quad":
                    group["lr"] = quad_base_lr if iteration >= quad_start_iter else 0.0
        if bool(getattr(opt, "use_camera_exposure", False)):
            for group in gaussians.optimizer.param_groups:
                if group["name"] == "camera_exposure":
                    group["lr"] = camera_exposure_base_lr if iteration >= camera_exposure_start_iter else 0.0

        # Late color-only stage: freeze geometry-related parameter groups, keep color groups trainable.
        if bool(getattr(opt, "late_color_only", False)) and (not late_color_applied) and iteration >= int(getattr(opt, "late_color_start_iter", 22000)):
            late_color_applied = True
            freeze_names = {"xyz", "opacity", "scaling", "rotation"}
            for group in gaussians.optimizer.param_groups:
                if group["name"] in freeze_names:
                    group["lr"] = 0.0
            late_cnet_lr = float(getattr(opt, "late_color_network_lr", 0.0))
            if late_cnet_lr > 0:
                for group in gaussians.optimizer.param_groups:
                    if group["name"] == "color_network":
                        group["lr"] = late_cnet_lr
            print(f"\n[ITER {iteration}] Late color-only stage enabled.")

        # Stage switch for strict two-stage schedule.
        if strict_two_stage and (not stage2_started) and iteration == refine_start_iter:
            print(f"\n[ITER {refine_start_iter}] Switching to Stage 2: Photometric Optimization")
            stage2_started = True
            if getattr(opt, 'stage2_reset_opacity', True) and (not bool(getattr(opt, 'disable_stage2_reset_opacity', False))):
                gaussians.reset_opacity()
            opt.lambda_dssim = float(getattr(opt, 'stage2_lambda_dssim', opt.lambda_dssim))
            if getattr(opt, 'stage2_disable_geometry_loss', True):
                opt.lambda_normal = 0.0
                opt.lambda_dist = 0.0
                opt.lambda_depth = 0.0
                opt.lambda_normal_mono = 0.0

        # Legacy dual-stage strategy (kept for backward compatibility).
        if (not strict_two_stage) and iteration == 15000 and hasattr(opt, 'dual_stage') and opt.dual_stage:
            print("\n[ITER 15000] Switching to Stage 2: Photometric Optimization")
            # 1. Reset Opacity to clear floaters
            gaussians.reset_opacity()
            # 2. Increase SSIM weight for better structure/texture
            opt.lambda_dssim = 0.4
            # 3. Turn off regularization completely
            opt.lambda_normal = 0.0
            opt.lambda_dist = 0.0
            opt.lambda_depth = 0.0
            opt.lambda_normal_mono = 0.0
            # 4. Stop densification (handled by densify_until_iter=15000)
            
        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        
        render_pkg = render(viewpoint_cam, gaussians, pipe, background, iteration=iteration)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        gt_image = viewpoint_cam.original_image.cuda()
        photo_image = image
        specular_field_sparse_loss = torch.tensor(0.0, device=image.device)
        specular_field_tv_loss = torch.tensor(0.0, device=image.device)
        specular_field_mean_for_log = 0.0
        em_specular_alpha_for_log = 0.0
        if bool(getattr(opt, "use_em_specular_field", False)) and iteration >= int(getattr(opt, "em_specular_start_iter", 4000)):
            spec_uid = str(getattr(viewpoint_cam, "uid", -1))
            if spec_uid in em_specular_field_maps:
                spec_lowres = em_specular_field_maps[spec_uid]
                decay_start = int(getattr(opt, "em_specular_decay_start_iter", refine_start_iter))
                stop_iter = int(getattr(opt, "em_specular_stop_iter", opt.iterations))
                if iteration <= decay_start:
                    em_spec_alpha = 1.0
                elif iteration >= stop_iter:
                    em_spec_alpha = 0.0
                else:
                    em_spec_alpha = max(0.0, 1.0 - (iteration - decay_start) / max(1, stop_iter - decay_start))
                spec_full = F.interpolate(
                    spec_lowres.unsqueeze(0),
                    size=(gt_image.shape[1], gt_image.shape[2]),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                photo_image = image + em_spec_alpha * spec_full.expand_as(image)
                specular_field_sparse_loss = em_spec_alpha * float(getattr(opt, "lambda_em_specular_sparse", 0.002)) * spec_lowres.mean()
                specular_field_tv_loss = em_spec_alpha * float(getattr(opt, "lambda_em_specular_smooth", 0.15)) * _tv_mean(spec_lowres)
                specular_field_mean_for_log = float(spec_lowres.mean().detach().item())
                em_specular_alpha_for_log = float(em_spec_alpha)
        elif bool(getattr(opt, "use_specular_field", False)) and iteration >= int(getattr(opt, "specular_field_start_iter", 4000)):
            spec_uid = str(getattr(viewpoint_cam, "uid", -1))
            if spec_uid in specular_field_maps:
                spec_lowres = F.softplus(specular_field_maps[spec_uid])
                spec_full = F.interpolate(
                    spec_lowres.unsqueeze(0),
                    size=(gt_image.shape[1], gt_image.shape[2]),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                photo_image = image + spec_full.expand_as(image)
                specular_field_sparse_loss = float(getattr(opt, "lambda_specular_field_sparse", 0.001)) * spec_lowres.mean()
                specular_field_tv_loss = float(getattr(opt, "lambda_specular_field_tv", 0.01)) * _tv_mean(spec_lowres)
                specular_field_mean_for_log = float(spec_lowres.mean().detach().item())
        dichro_conf_mean_for_log = 0.0
        if bool(getattr(opt, "use_dichromatic_projection", False)) and iteration >= int(getattr(opt, "dichro_start_iter", 3000)):
            with torch.no_grad():
                dichro_conf = _compute_dichromatic_confidence(
                    photo_image.detach(),
                    gt_image.detach(),
                    residual_sigma=float(getattr(opt, "dichro_residual_sigma", 0.05)),
                    highlight_kernel=int(getattr(opt, "dichro_highlight_kernel", 9)),
                )
                if viewpoint_cam.gt_alpha_mask is not None:
                    dichro_conf = dichro_conf * viewpoint_cam.gt_alpha_mask.to(dtype=image.dtype)
                dichro_conf = torch.clamp(
                    float(getattr(opt, "dichro_strength", 1.0)) * dichro_conf,
                    min=0.0,
                    max=1.0,
                )
            residual_rgb = photo_image - gt_image
            residual_gray = residual_rgb.mean(dim=0, keepdim=True)
            residual_chroma = residual_rgb - residual_gray
            projected_residual = residual_chroma + float(getattr(opt, "dichro_gray_scale", 0.25)) * residual_gray
            photo_image = gt_image + (1.0 - dichro_conf) * residual_rgb + dichro_conf * projected_residual
            dichro_conf_mean_for_log = float(dichro_conf.mean().item())
        l1_map = torch.abs(photo_image - gt_image)
        H, W = image.shape[1], image.shape[2]
        pix_weight = torch.ones((1, H, W), device=image.device, dtype=image.dtype)
        use_weighted_l1 = False
        specular_weight_mean_for_log = 1.0

        # Alpha-weighted photometric loss: emphasize opaque foreground regions
        if bool(getattr(opt, "use_alpha_weight", False)) and ("rend_alpha" in render_pkg):
            base = float(getattr(opt, "alpha_weight_base", 0.3))
            gain = float(getattr(opt, "alpha_weight_gain", 0.7))
            alpha = render_pkg["rend_alpha"]
            pix_weight = pix_weight * (base + gain * alpha.clamp(0.0, 1.0))
            use_weighted_l1 = True

        # Object-centric ROI weighting to reduce background dominance (e.g., trees)
        focus_boost = float(getattr(opt, "focus_center_boost", 0.0))
        focus_sigma = float(getattr(opt, "focus_center_sigma", 0.30))
        focus_outer = float(getattr(opt, "focus_outer_weight", 1.0))
        focus_alpha_boost = float(getattr(opt, "focus_alpha_boost", 0.0))
        focus_start = int(getattr(opt, "focus_start_iter", 0))
        focus_end = int(getattr(opt, "focus_end_iter", opt.iterations))
        focus_active = (iteration >= focus_start) and (iteration <= focus_end) and (
            focus_boost > 0.0 or focus_outer < 1.0 or focus_alpha_boost > 0.0
        )
        if focus_active:
            with torch.no_grad():
                ys = torch.linspace(-1.0, 1.0, H, device=image.device, dtype=image.dtype).view(H, 1)
                xs = torch.linspace(-1.0, 1.0, W, device=image.device, dtype=image.dtype).view(1, W)
                sigma2 = max(1e-6, focus_sigma * focus_sigma)
                center_map = torch.exp(-0.5 * (xs * xs + ys * ys) / sigma2).unsqueeze(0)  # [1,H,W]
                if focus_outer < 1.0:
                    focus_outer = max(0.05, min(1.0, focus_outer))
                    pix_weight = pix_weight * (focus_outer + (1.0 - focus_outer) * center_map)
                if focus_boost > 0.0:
                    pix_weight = pix_weight * (1.0 + focus_boost * center_map)
                if focus_alpha_boost > 0.0 and viewpoint_cam.gt_alpha_mask is not None:
                    alpha_mask = (viewpoint_cam.gt_alpha_mask > 0.5).to(dtype=image.dtype)
                    pix_weight = pix_weight * (1.0 + focus_alpha_boost * alpha_mask)
            use_weighted_l1 = True

        # Automatic foreground-like focus weighting from hard-error regions.
        auto_focus_active = False
        auto_mask_mean = 0.0
        use_auto_focus = bool(getattr(opt, "use_auto_focus_mask", False))
        auto_focus_weight = float(getattr(opt, "auto_focus_weight", 0.0))
        auto_focus_start = int(getattr(opt, "auto_focus_start_iter", 4000))
        auto_focus_end = int(getattr(opt, "auto_focus_end_iter", opt.iterations))
        if use_auto_focus and auto_focus_weight > 0.0 and (iteration >= auto_focus_start) and (iteration <= auto_focus_end):
            with torch.no_grad():
                use_alpha_direct = bool(getattr(opt, "auto_focus_prefer_alpha", True)) and (viewpoint_cam.gt_alpha_mask is not None)
                if use_alpha_direct:
                    auto_mask = (viewpoint_cam.gt_alpha_mask > 0.5).to(dtype=image.dtype)
                else:
                    err_map = torch.mean(torch.abs(photo_image.detach() - gt_image.detach()), dim=0, keepdim=True)
                    af_ds = max(1, int(getattr(opt, "auto_focus_downsample", 4)))
                    if af_ds > 1:
                        err_small = F.avg_pool2d(err_map.unsqueeze(0), kernel_size=af_ds, stride=af_ds).squeeze(0)
                    else:
                        err_small = err_map
                    af_ratio = float(getattr(opt, "auto_focus_ratio", 0.18))
                    af_ratio = min(0.8, max(0.01, af_ratio))
                    k = int(err_small.numel() * af_ratio)
                    k = max(1, min(k, err_small.numel()))
                    thr = torch.topk(err_small.reshape(-1), k=k, largest=True).values[-1]
                    mask_small = (err_small >= thr).float()
                    smooth_k = max(1, int(getattr(opt, "auto_focus_smooth_kernel", 11)))
                    if smooth_k % 2 == 0:
                        smooth_k += 1
                    if smooth_k > 1:
                        pad = smooth_k // 2
                        mask_small = F.avg_pool2d(mask_small.unsqueeze(0), kernel_size=smooth_k, stride=1, padding=pad).squeeze(0)
                    if af_ds > 1:
                        auto_mask = F.interpolate(
                            mask_small.unsqueeze(0),
                            size=(H, W),
                            mode="bilinear",
                            align_corners=False
                        ).squeeze(0)
                    else:
                        auto_mask = mask_small
                    auto_mask = torch.clamp(auto_mask, 0.0, 1.0)

                af_outer = float(getattr(opt, "auto_focus_outer_weight", 1.0))
                af_outer = min(1.0, max(0.05, af_outer))
                af_center_bias = float(getattr(opt, "auto_focus_center_bias", 0.0))
                af_center_sigma = float(getattr(opt, "auto_focus_center_sigma", 0.35))
                if af_center_bias > 0.0:
                    ys = torch.linspace(-1.0, 1.0, H, device=image.device, dtype=image.dtype).view(H, 1)
                    xs = torch.linspace(-1.0, 1.0, W, device=image.device, dtype=image.dtype).view(1, W)
                    sigma2_cb = max(1e-6, af_center_sigma * af_center_sigma)
                    center_bias = torch.exp(-0.5 * (xs * xs + ys * ys) / sigma2_cb).unsqueeze(0)
                    auto_mask = torch.clamp(auto_mask + af_center_bias * center_bias, 0.0, 1.0)

                if af_outer < 1.0:
                    pix_weight = pix_weight * (af_outer + (1.0 - af_outer) * auto_mask)
                pix_weight = pix_weight * (1.0 + auto_focus_weight * auto_mask)
                auto_focus_active = True
                auto_mask_mean = float(auto_mask.mean().item())
            use_weighted_l1 = True

        hard_ratio = float(getattr(opt, "hard_pixel_ratio", 0.0))
        hard_boost = float(getattr(opt, "hard_pixel_boost", 0.0))
        hard_start = int(getattr(opt, "hard_pixel_start_iter", 22000))
        if hard_ratio > 0 and hard_boost > 0 and iteration >= hard_start:
            with torch.no_grad():
                err_map = torch.mean(torch.abs(photo_image.detach() - gt_image.detach()), dim=0, keepdim=True)
                k = int(err_map.numel() * hard_ratio)
                k = max(1, min(k, err_map.numel()))
                thr = torch.topk(err_map.reshape(-1), k=k, largest=True).values[-1]
                hard_mask = (err_map >= thr).float()
                pix_weight = pix_weight * (1.0 + hard_boost * hard_mask)
            use_weighted_l1 = True

        confidence_focus_mean_for_log = 0.0
        if bool(getattr(opt, "use_confidence_focus", False)) and float(getattr(opt, "confidence_focus_beta", 0.0)) > 0.0:
            focus_start = int(getattr(opt, "confidence_focus_start_iter", 25001))
            focus_end = int(getattr(opt, "confidence_focus_end_iter", 30000))
            focus_ramp_end = int(getattr(opt, "confidence_focus_ramp_end_iter", 0))
            focus_interval = max(1, int(getattr(opt, "confidence_focus_interval", 4)))
            focus_active = iteration >= focus_start and (focus_end <= 0 or iteration <= focus_end)
            if focus_active and (iteration % focus_interval == 0):
                focus_beta = float(getattr(opt, "confidence_focus_beta", 0.0))
                if focus_ramp_end > focus_start:
                    ramp_alpha = min(1.0, max(0.0, float(iteration - focus_start + 1) / float(focus_ramp_end - focus_start + 1)))
                    focus_beta = focus_beta * ramp_alpha
                with torch.no_grad():
                    alpha_mask = viewpoint_cam.gt_alpha_mask if viewpoint_cam.gt_alpha_mask is not None else None
                    focus_weight, confidence_focus_mean_for_log = _compute_confidence_focus_weight(
                        photo_image,
                        gt_image,
                        opt,
                        alpha_mask=alpha_mask,
                        beta_override=focus_beta,
                    )
                    pix_weight = pix_weight * focus_weight
                use_weighted_l1 = True

        trim_keep_mean_for_log = 1.0
        if bool(getattr(opt, "use_trimmed_photo", False)):
            trim_start_ratio = float(getattr(opt, "trimmed_photo_start_ratio", 0.25))
            trim_end_ratio = float(getattr(opt, "trimmed_photo_end_ratio", 0.0))
            trim_start_iter = int(getattr(opt, "trimmed_photo_start_iter", 0))
            trim_end_iter = int(getattr(opt, "trimmed_photo_end_iter", 18000))
            trim_interval = max(1, int(getattr(opt, "trimmed_photo_interval", 4)))
            trim_ds = max(1, int(getattr(opt, "trimmed_photo_downsample", 8)))
            if iteration <= trim_start_iter:
                trim_ratio = trim_start_ratio
            elif iteration >= trim_end_iter:
                trim_ratio = trim_end_ratio
            else:
                alpha_trim = (iteration - trim_start_iter) / max(1, trim_end_iter - trim_start_iter)
                trim_ratio = trim_start_ratio + alpha_trim * (trim_end_ratio - trim_start_ratio)
            trim_ratio = max(0.0, min(0.95, trim_ratio))
            if trim_ratio > 0.0 and (iteration % trim_interval == 0):
                with torch.no_grad():
                    trim_err = torch.mean(l1_map.detach(), dim=0, keepdim=True)
                    if trim_ds > 1:
                        trim_err_small = F.avg_pool2d(trim_err.unsqueeze(0), kernel_size=trim_ds, stride=trim_ds).squeeze(0)
                    else:
                        trim_err_small = trim_err
                    keep_ratio = max(0.05, 1.0 - trim_ratio)
                    k = int(keep_ratio * trim_err_small.numel())
                    k = max(1, min(k, trim_err_small.numel()))
                    thr = torch.topk(trim_err_small.reshape(-1), k=k, largest=False).values[-1]
                    keep_mask_small = (trim_err_small <= thr).float()
                    if trim_ds > 1:
                        keep_mask = F.interpolate(
                            keep_mask_small.unsqueeze(0),
                            size=(H, W),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                        keep_mask = (keep_mask >= 0.5).to(dtype=image.dtype)
                    else:
                        keep_mask = keep_mask_small
                    pix_weight = pix_weight * keep_mask
                    trim_keep_mean_for_log = float(keep_mask.mean().item())
                use_weighted_l1 = True

        # Specular suppression: downweight local bright low-saturation highlights
        # following a dichromatic-style assumption for reflective outliers.
        use_specular_suppression = bool(getattr(opt, "use_specular_suppression", False))
        if use_specular_suppression and iteration >= int(getattr(opt, "specular_start_iter", 4000)):
            with torch.no_grad():
                rgb_max = gt_image.amax(dim=0, keepdim=True)
                rgb_min = gt_image.amin(dim=0, keepdim=True)
                saturation = (rgb_max - rgb_min) / (rgb_max + 1e-4)
                luma = (
                    0.299 * gt_image[0:1] +
                    0.587 * gt_image[1:2] +
                    0.114 * gt_image[2:3]
                )
                k = max(3, int(getattr(opt, "specular_highlight_kernel", 9)))
                if k % 2 == 0:
                    k += 1
                pad = k // 2
                local_base = F.avg_pool2d(luma.unsqueeze(0), kernel_size=k, stride=1, padding=pad).squeeze(0)
                highlight = torch.relu((luma - local_base) / (local_base + 1e-3))
                spec_score = highlight * torch.clamp(1.0 - saturation, 0.0, 1.0)
                spec_score = spec_score / (spec_score.amax().detach() + 1e-6)
                suppress_strength = float(getattr(opt, "specular_strength", 0.5))
                min_weight = float(getattr(opt, "specular_min_weight", 0.35))
                spec_weight = 1.0 - suppress_strength * torch.clamp(spec_score, 0.0, 1.0)
                spec_weight = torch.clamp(spec_weight, min=min_weight, max=1.0)
                pix_weight = pix_weight * spec_weight
                specular_weight_mean_for_log = float(spec_weight.mean().item())
            use_weighted_l1 = True

        ordinal_loss = torch.tensor(0.0, device=image.device)
        ordinal_conf_mean_for_log = 1.0
        ordinal_weight_mean_for_log = 0.0
        ordinal_conf_small = None
        if bool(getattr(opt, "use_ordinal_consensus", False)) and float(getattr(opt, "lambda_ordinal", 0.0)) > 0.0:
            ord_start = int(getattr(opt, "ordinal_start_iter", 2000))
            ord_end = int(getattr(opt, "ordinal_end_iter", 0))
            ord_interval = max(1, int(getattr(opt, "ordinal_interval", 2)))
            ord_active = iteration >= ord_start and (ord_end <= 0 or iteration <= ord_end)
            if ord_active:
                ord_uid = str(getattr(viewpoint_cam, "uid", -1))
                ordinal_conf_small = ordinal_confidence_maps.get(ord_uid, None)
                if ordinal_conf_small is not None:
                    ord_shape = ordinal_conf_small.shape[-2:]
                    if iteration % ord_interval == 0:
                        with torch.no_grad():
                            pred_small_det = F.adaptive_avg_pool2d(photo_image.detach().unsqueeze(0), output_size=ord_shape).squeeze(0)
                            gt_small_det = F.adaptive_avg_pool2d(gt_image.detach().unsqueeze(0), output_size=ord_shape).squeeze(0)
                            new_conf = _compute_diffuse_confidence(
                                pred_small_det,
                                gt_small_det,
                                residual_sigma=float(getattr(opt, "ordinal_residual_sigma", 0.10)),
                                spec_strength=float(getattr(opt, "ordinal_spec_strength", 0.5)),
                                min_conf=float(getattr(opt, "ordinal_conf_min", 0.35)),
                                highlight_kernel=int(getattr(opt, "ordinal_highlight_kernel", 9)),
                            )
                            if viewpoint_cam.gt_alpha_mask is not None:
                                alpha_small = F.adaptive_avg_pool2d(
                                    viewpoint_cam.gt_alpha_mask.unsqueeze(0), output_size=ord_shape
                                ).squeeze(0).to(dtype=image.dtype)
                                new_conf = alpha_small * new_conf + (1.0 - alpha_small)
                            conf_ema = float(getattr(opt, "ordinal_conf_ema", 0.8))
                            conf_ema = min(max(conf_ema, 0.0), 0.999)
                            ordinal_conf_small.mul_(conf_ema).add_((1.0 - conf_ema) * new_conf)

                    ordinal_conf_up = F.interpolate(
                        ordinal_conf_small.unsqueeze(0),
                        size=(H, W),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                    pix_weight = pix_weight * ordinal_conf_up
                    use_weighted_l1 = True
                    ordinal_conf_mean_for_log = float(ordinal_conf_small.mean().item())
                    ordinal_weight_mean_for_log = float((1.0 - ordinal_conf_small).mean().item())

                    if iteration % ord_interval == 0:
                        pred_small = F.adaptive_avg_pool2d(photo_image.unsqueeze(0), output_size=ord_shape).squeeze(0)
                        gt_small = F.adaptive_avg_pool2d(gt_image.unsqueeze(0), output_size=ord_shape).squeeze(0)
                        ordinal_weight = torch.clamp(1.0 - ordinal_conf_small, min=0.0, max=1.0)
                        if viewpoint_cam.gt_alpha_mask is not None:
                            alpha_small = F.adaptive_avg_pool2d(
                                viewpoint_cam.gt_alpha_mask.unsqueeze(0), output_size=ord_shape
                            ).squeeze(0).to(dtype=image.dtype)
                            ordinal_weight = ordinal_weight * alpha_small
                        if float(ordinal_weight.sum().item()) > 1e-6:
                            ordinal_loss = float(getattr(opt, "lambda_ordinal", 0.05)) * _compute_soft_census_loss(
                                pred_small,
                                gt_small,
                                tau=float(getattr(opt, "ordinal_tau", 0.15)),
                                radius=int(getattr(opt, "ordinal_patch_radius", 1)),
                                weight=ordinal_weight,
                            )

        retinex_loss = torch.tensor(0.0, device=image.device)
        retinex_conf_mean_for_log = 1.0
        retinex_detail_mean_for_log = 0.0
        if bool(getattr(opt, "use_retinex_consensus", False)):
            retinex_start = int(getattr(opt, "retinex_start_iter", 2000))
            retinex_interval = max(1, int(getattr(opt, "retinex_interval", 2)))
            if iteration >= retinex_start and (iteration % retinex_interval == 0):
                rds = max(1, int(getattr(opt, "retinex_downsample", 4)))
                if rds > 1:
                    pred_small = F.avg_pool2d(photo_image.unsqueeze(0), kernel_size=rds, stride=rds).squeeze(0)
                    gt_small = F.avg_pool2d(gt_image.unsqueeze(0), kernel_size=rds, stride=rds).squeeze(0)
                    alpha_small = None
                    if viewpoint_cam.gt_alpha_mask is not None:
                        alpha_small = F.avg_pool2d(
                            viewpoint_cam.gt_alpha_mask.unsqueeze(0), kernel_size=rds, stride=rds
                        ).squeeze(0).to(dtype=image.dtype)
                else:
                    pred_small = photo_image
                    gt_small = gt_image
                    alpha_small = viewpoint_cam.gt_alpha_mask.to(dtype=image.dtype) if viewpoint_cam.gt_alpha_mask is not None else None

                retinex_conf = _compute_diffuse_confidence(
                    pred_small.detach(),
                    gt_small.detach(),
                    residual_sigma=float(getattr(opt, "retinex_residual_sigma", 0.12)),
                    spec_strength=float(getattr(opt, "retinex_spec_strength", 0.35)),
                    min_conf=float(getattr(opt, "retinex_conf_min", 0.45)),
                    highlight_kernel=int(getattr(opt, "retinex_highlight_kernel", 9)),
                )
                if alpha_small is not None:
                    retinex_conf = alpha_small * retinex_conf + (1.0 - alpha_small)

                base_weight = retinex_conf
                detail_weight = torch.clamp(1.0 - retinex_conf, min=0.0, max=1.0)
                retinex_conf_mean_for_log = float(retinex_conf.mean().item())
                retinex_detail_mean_for_log = float(detail_weight.mean().item())

                base_loss = float(getattr(opt, "lambda_retinex_base", 0.08)) * _compute_weighted_charbonnier_loss(
                    pred_small,
                    gt_small,
                    sigma=float(getattr(opt, "retinex_charb_sigma", 0.01)),
                    power=float(getattr(opt, "retinex_charb_power", 0.5)),
                    weight=base_weight,
                )

                detail_kernel = max(3, int(getattr(opt, "retinex_detail_kernel", 3)))
                if detail_kernel % 2 == 0:
                    detail_kernel += 1
                pad = detail_kernel // 2
                pred_base_local = F.avg_pool2d(pred_small.unsqueeze(0), kernel_size=detail_kernel, stride=1, padding=pad).squeeze(0)
                gt_base_local = F.avg_pool2d(gt_small.unsqueeze(0), kernel_size=detail_kernel, stride=1, padding=pad).squeeze(0)
                pred_detail = pred_small - pred_base_local
                gt_detail = gt_small - gt_base_local
                detail_loss = torch.tensor(0.0, device=image.device)
                if float(detail_weight.sum().item()) > 1e-6:
                    detail_loss = float(getattr(opt, "lambda_retinex_detail", 0.03)) * _compute_soft_census_loss(
                        pred_detail,
                        gt_detail,
                        tau=float(getattr(opt, "retinex_tau", 0.20)),
                        radius=int(getattr(opt, "retinex_patch_radius", 1)),
                        weight=detail_weight,
                    )
                retinex_loss = base_loss + detail_loss

        use_robust_photo = bool(getattr(opt, "use_robust_photo", False))
        if use_robust_photo:
            sigma2 = float(getattr(opt, "photo_charb_sigma", 0.01)) ** 2
            power = float(getattr(opt, "photo_charb_power", 0.5))
            charb = torch.pow(l1_map * l1_map + sigma2, power)  # l1_map is |res|
            if use_weighted_l1:
                if bool(getattr(opt, "normalize_pix_weight", True)):
                    pix_weight = pix_weight * (pix_weight.numel() / (pix_weight.sum() + 1e-6))
                Ll1 = (charb * pix_weight).sum() / (pix_weight.sum() * 3.0 + 1e-6)
            else:
                Ll1 = charb.mean()
        else:
            if use_weighted_l1:
                if bool(getattr(opt, "normalize_pix_weight", True)):
                    pix_weight = pix_weight * (pix_weight.numel() / (pix_weight.sum() + 1e-6))
                Ll1 = (l1_map * pix_weight).sum() / (pix_weight.sum() * 3.0 + 1e-6)
            else:
                Ll1 = l1_loss(image, gt_image)
        focus_active_for_log = bool(focus_active)
        auto_focus_active_for_log = bool(auto_focus_active)
        auto_mask_mean_for_log = float(auto_mask_mean)
        pix_weight_mean_for_log = float(pix_weight.mean().item()) if use_weighted_l1 else 1.0
        specular_weight_mean_for_log = float(specular_weight_mean_for_log)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(photo_image, gt_image))
        teacher_loss = torch.tensor(0.0, device=image.device)
        teacher_weight_mean_for_log = 0.0
        teacher_end_iter = int(getattr(opt, "teacher_end_iter", 18000))
        teacher_active = (
            teacher_enabled
            and iteration >= int(getattr(opt, "teacher_start_iter", 2500))
            and (teacher_end_iter <= 0 or iteration <= teacher_end_iter)
            and (iteration % max(1, int(getattr(opt, "teacher_interval", 2))) == 0)
        )
        if teacher_active:
            teacher_image = _get_teacher_image(
                viewpoint_cam.image_name,
                teacher_image_paths,
                teacher_image_cache,
                (gt_image.shape[1], gt_image.shape[2]),
                image.device,
            )
            if teacher_image is not None:
                with torch.no_grad():
                    pred_err = torch.mean(torch.abs(photo_image.detach() - gt_image.detach()), dim=0, keepdim=True)
                    teacher_err = torch.mean(torch.abs(teacher_image - gt_image.detach()), dim=0, keepdim=True)
                    teacher_weight = torch.clamp(
                        (pred_err - teacher_err - float(getattr(opt, "teacher_advantage_margin", 0.002)))
                        / (pred_err + 1e-6),
                        min=0.0,
                        max=1.0,
                    )
                    teacher_conf_power = float(getattr(opt, "teacher_conf_power", 1.0))
                    if teacher_conf_power != 1.0:
                        teacher_weight = torch.pow(teacher_weight, teacher_conf_power)
                    if bool(getattr(opt, "teacher_use_alpha_mask", True)) and viewpoint_cam.gt_alpha_mask is not None:
                        teacher_weight = teacher_weight * viewpoint_cam.gt_alpha_mask.to(dtype=photo_image.dtype)
                    teacher_weight_mean_for_log = float(teacher_weight.mean().item())
                teacher_term = _compute_weighted_charbonnier_loss(
                    photo_image,
                    teacher_image,
                    sigma=float(getattr(opt, "teacher_charb_sigma", getattr(opt, "photo_charb_sigma", 0.01))),
                    power=float(getattr(opt, "teacher_charb_power", getattr(opt, "photo_charb_power", 0.5))),
                    weight=teacher_weight,
                )
                teacher_dssim_weight = float(getattr(opt, "teacher_dssim_weight", 0.0))
                if teacher_dssim_weight > 0.0:
                    teacher_term = (1.0 - teacher_dssim_weight) * teacher_term + teacher_dssim_weight * (
                        1.0 - ssim(photo_image, teacher_image)
                    )
                teacher_loss = float(getattr(opt, "lambda_teacher", 0.0)) * teacher_term

        ngf_loss = torch.tensor(0.0, device=image.device)
        if bool(getattr(opt, "use_ngf_photo", False)) and float(getattr(opt, "lambda_ngf", 0.0)) > 0.0:
            ngf_start_iter = int(getattr(opt, "ngf_start_iter", 2000))
            ngf_interval = max(1, int(getattr(opt, "ngf_interval", 2)))
            if iteration >= ngf_start_iter and (iteration % ngf_interval == 0):
                ngf_ds = max(1, int(getattr(opt, "ngf_downsample", 4)))
                if ngf_ds > 1:
                    pred_ngf = F.avg_pool2d(photo_image.unsqueeze(0), kernel_size=ngf_ds, stride=ngf_ds).squeeze(0)
                    gt_ngf = F.avg_pool2d(gt_image.unsqueeze(0), kernel_size=ngf_ds, stride=ngf_ds).squeeze(0)
                else:
                    pred_ngf = photo_image
                    gt_ngf = gt_image
                ngf_eps = float(getattr(opt, "ngf_epsilon", 0.05))
                ngf_loss = float(getattr(opt, "lambda_ngf", 0.0)) * _compute_ngf_loss(pred_ngf, gt_ngf, ngf_eps)

        exposure_aligned_loss = torch.tensor(0.0, device=image.device)
        exposure_aligned_scale_for_log = 1.0
        if bool(getattr(opt, "use_exposure_aligned_photo", False)) and float(getattr(opt, "lambda_exposure_aligned", 0.0)) > 0.0:
            aligned_start = int(getattr(opt, "exposure_aligned_start_iter", 0))
            aligned_end = int(getattr(opt, "exposure_aligned_end_iter", 18000))
            aligned_interval = max(1, int(getattr(opt, "exposure_aligned_interval", 2)))
            aligned_active = iteration >= aligned_start and (aligned_end <= 0 or iteration < aligned_end)
            if aligned_active and (iteration % aligned_interval == 0):
                alpha_mask = viewpoint_cam.gt_alpha_mask if viewpoint_cam.gt_alpha_mask is not None else None
                exposure_aligned_loss, exposure_aligned_scale_for_log = _compute_exposure_aligned_photo_loss(
                    photo_image,
                    gt_image,
                    opt,
                    alpha_mask=alpha_mask,
                )

        confidence_tail_loss = torch.tensor(0.0, device=image.device)
        confidence_tail_scale_for_log = 1.0
        confidence_tail_conf_mean_for_log = 1.0
        confidence_tail_inv_mean_for_log = 0.0
        confidence_tail_alpha_for_log = 0.0
        if bool(getattr(opt, "use_confidence_invariant_tail", False)) and (
            float(getattr(opt, "lambda_confidence_tail_photo", 0.0)) > 0.0
            or float(getattr(opt, "lambda_confidence_tail_chroma", 0.0)) > 0.0
        ):
            conf_start = int(getattr(opt, "confidence_tail_start_iter", 25001))
            conf_ramp_end = int(getattr(opt, "confidence_tail_ramp_end_iter", 0))
            conf_end = int(getattr(opt, "confidence_tail_end_iter", 30000))
            conf_interval = max(1, int(getattr(opt, "confidence_tail_interval", 6)))
            conf_active = iteration >= conf_start and (conf_end <= 0 or iteration <= conf_end)
            if conf_active and (iteration % conf_interval == 0):
                alpha_mask = viewpoint_cam.gt_alpha_mask if viewpoint_cam.gt_alpha_mask is not None else None
                conf_tail_terms = _compute_confidence_invariant_tail_loss(
                    photo_image,
                    gt_image,
                    opt,
                    alpha_mask=alpha_mask,
                    pix_weight=pix_weight if use_weighted_l1 else None,
                )
                conf_alpha = 1.0
                if conf_ramp_end > conf_start:
                    conf_alpha = max(
                        0.0,
                        min(1.0, (iteration - conf_start + 1) / float(max(1, conf_ramp_end - conf_start + 1))),
                    )
                confidence_tail_loss = float(conf_alpha) * conf_tail_terms["total"]
                confidence_tail_scale_for_log = conf_tail_terms["scale"]
                confidence_tail_conf_mean_for_log = conf_tail_terms["conf_mean"]
                confidence_tail_inv_mean_for_log = conf_tail_terms["inv_mean"]
                confidence_tail_alpha_for_log = float(conf_alpha)

        pde_loss = torch.tensor(0.0, device=image.device)
        pde_cond_mean_for_log = 0.0
        pde_delta_mean_for_log = 0.0
        pde_alpha_for_log = 0.0
        if bool(getattr(opt, "use_neural_pde", False)):
            pde_start = int(getattr(opt, "pde_start_iter", 3000))
            pde_interval = max(1, int(getattr(opt, "pde_interval", 4)))
            pde_decay_start = int(getattr(opt, "pde_decay_start_iter", 0))
            pde_stop_iter = int(getattr(opt, "pde_stop_iter", 0))
            pde_alpha = 1.0
            if pde_stop_iter > 0:
                if iteration >= pde_stop_iter:
                    pde_alpha = 0.0
                elif pde_decay_start > 0 and iteration > pde_decay_start:
                    denom = max(1, pde_stop_iter - pde_decay_start)
                    pde_alpha = max(0.0, 1.0 - (iteration - pde_decay_start) / float(denom))
            pde_alpha_for_log = float(pde_alpha)
            if iteration >= pde_start and pde_alpha > 0.0 and (iteration % pde_interval == 0):
                alpha_mask = viewpoint_cam.gt_alpha_mask if viewpoint_cam.gt_alpha_mask is not None else None
                pde_terms = _compute_pde_diffuse_terms(
                    image,
                    gt_image,
                    gaussians,
                    opt,
                    alpha_mask=alpha_mask,
                )
                pde_loss = pde_alpha * pde_terms["total"]
                pde_cond_mean_for_log = float(pde_terms["cond_mean"].item())
                pde_delta_mean_for_log = float(pde_terms["delta_mean"].item())

        chroma_loss = torch.tensor(0.0, device=image.device)
        if bool(getattr(opt, "use_chromaticity_loss", False)) and float(getattr(opt, "lambda_chromaticity", 0.0)) > 0.0:
            chroma_start_iter = int(getattr(opt, "chromaticity_start_iter", 4000))
            chroma_end_iter = int(getattr(opt, "chromaticity_end_iter", 0))
            chroma_interval = max(1, int(getattr(opt, "chromaticity_interval", 2)))
            chroma_active = iteration >= chroma_start_iter and (chroma_end_iter <= 0 or iteration <= chroma_end_iter)
            if chroma_active and (iteration % chroma_interval == 0):
                chroma_ds = max(1, int(getattr(opt, "chromaticity_downsample", 4)))
                if chroma_ds > 1:
                    # Keep chromaticity supervision aligned with the active photometric target.
                    pred_rgb = F.avg_pool2d(photo_image.unsqueeze(0), kernel_size=chroma_ds, stride=chroma_ds).squeeze(0)
                    gt_rgb = F.avg_pool2d(gt_image.unsqueeze(0), kernel_size=chroma_ds, stride=chroma_ds).squeeze(0)
                    if use_weighted_l1:
                        chroma_pix_weight = F.avg_pool2d(
                            pix_weight.unsqueeze(0), kernel_size=chroma_ds, stride=chroma_ds
                        ).squeeze(0)
                    else:
                        chroma_pix_weight = None
                else:
                    pred_rgb = photo_image
                    gt_rgb = gt_image
                    chroma_pix_weight = pix_weight if use_weighted_l1 else None

                pred_sum = pred_rgb.sum(dim=0, keepdim=True).clamp_min(1e-3)
                gt_sum = gt_rgb.sum(dim=0, keepdim=True).clamp_min(1e-3)
                pred_chroma = pred_rgb / pred_sum
                gt_chroma = gt_rgb / gt_sum
                chroma_err = torch.abs(pred_chroma - gt_chroma)
                min_intensity = float(getattr(opt, "chromaticity_min_intensity", 0.05))
                chroma_mask = (gt_sum / 3.0 >= min_intensity).to(dtype=image.dtype)
                chroma_weight = chroma_mask
                if chroma_pix_weight is not None:
                    chroma_weight = chroma_weight * chroma_pix_weight
                chroma_loss = float(getattr(opt, "lambda_chromaticity", 0.0)) * (
                    (chroma_err * chroma_weight).sum() / (chroma_weight.sum() * 3.0 + 1e-6)
                )

        color_ray_loss = torch.tensor(0.0, device=image.device)
        color_ray_parallel_loss = torch.tensor(0.0, device=image.device)
        if bool(getattr(opt, "use_color_ray_loss", False)) and (
            float(getattr(opt, "lambda_color_ray_orth", 0.0)) > 0.0
            or float(getattr(opt, "lambda_color_ray_parallel", 0.0)) > 0.0
        ):
            color_ray_start_iter = int(getattr(opt, "color_ray_start_iter", 3000))
            color_ray_end_iter = int(getattr(opt, "color_ray_end_iter", 0))
            color_ray_interval = max(1, int(getattr(opt, "color_ray_interval", 12)))
            color_ray_active = iteration >= color_ray_start_iter and (
                color_ray_end_iter <= 0 or iteration <= color_ray_end_iter
            )
            if color_ray_active and (iteration % color_ray_interval == 0):
                color_ray_ds = max(1, int(getattr(opt, "color_ray_downsample", 8)))
                if color_ray_ds > 1:
                    pred_rgb = F.avg_pool2d(photo_image.unsqueeze(0), kernel_size=color_ray_ds, stride=color_ray_ds).squeeze(0)
                    gt_rgb = F.avg_pool2d(gt_image.unsqueeze(0), kernel_size=color_ray_ds, stride=color_ray_ds).squeeze(0)
                    color_ray_weight = None
                    if use_weighted_l1:
                        color_ray_weight = F.avg_pool2d(
                            pix_weight.unsqueeze(0), kernel_size=color_ray_ds, stride=color_ray_ds
                        ).squeeze(0)
                else:
                    pred_rgb = photo_image
                    gt_rgb = gt_image
                    color_ray_weight = pix_weight if use_weighted_l1 else None

                min_intensity = float(getattr(opt, "color_ray_min_intensity", 0.05))
                if min_intensity > 0.0:
                    intensity_mask = (gt_rgb.mean(dim=0, keepdim=True) >= min_intensity).to(dtype=image.dtype)
                    color_ray_weight = intensity_mask if color_ray_weight is None else (color_ray_weight * intensity_mask)

                if color_ray_weight is None or float(color_ray_weight.sum().item()) > 1e-6:
                    orth_term, parallel_term = _compute_color_ray_residual_terms(
                        pred_rgb,
                        gt_rgb,
                        eps=float(getattr(opt, "color_ray_eps", 0.05)),
                        weight=color_ray_weight,
                    )
                    color_ray_loss = float(getattr(opt, "lambda_color_ray_orth", 0.0)) * orth_term
                    color_ray_parallel_loss = float(getattr(opt, "lambda_color_ray_parallel", 0.0)) * parallel_term

        log_chroma_loss = torch.tensor(0.0, device=image.device)
        log_chroma_grad_loss = torch.tensor(0.0, device=image.device)
        if bool(getattr(opt, "use_log_chromaticity_loss", False)) and (
            float(getattr(opt, "lambda_log_chromaticity", 0.0)) > 0.0
            or float(getattr(opt, "lambda_log_chroma_grad", 0.0)) > 0.0
        ):
            log_chroma_start_iter = int(getattr(opt, "log_chroma_start_iter", 3000))
            log_chroma_end_iter = int(getattr(opt, "log_chroma_end_iter", 0))
            log_chroma_interval = max(1, int(getattr(opt, "log_chroma_interval", 8)))
            log_chroma_active = iteration >= log_chroma_start_iter and (
                log_chroma_end_iter <= 0 or iteration <= log_chroma_end_iter
            )
            if log_chroma_active and (iteration % log_chroma_interval == 0):
                log_chroma_ds = max(1, int(getattr(opt, "log_chroma_downsample", 8)))
                if log_chroma_ds > 1:
                    pred_rgb = F.avg_pool2d(photo_image.unsqueeze(0), kernel_size=log_chroma_ds, stride=log_chroma_ds).squeeze(0)
                    gt_rgb = F.avg_pool2d(gt_image.unsqueeze(0), kernel_size=log_chroma_ds, stride=log_chroma_ds).squeeze(0)
                    log_chroma_weight = None
                    if use_weighted_l1:
                        log_chroma_weight = F.avg_pool2d(
                            pix_weight.unsqueeze(0), kernel_size=log_chroma_ds, stride=log_chroma_ds
                        ).squeeze(0)
                    if viewpoint_cam.gt_alpha_mask is not None:
                        alpha_small = F.avg_pool2d(
                            viewpoint_cam.gt_alpha_mask.unsqueeze(0), kernel_size=log_chroma_ds, stride=log_chroma_ds
                        ).squeeze(0).to(dtype=image.dtype)
                        log_chroma_weight = alpha_small if log_chroma_weight is None else (log_chroma_weight * alpha_small)
                else:
                    pred_rgb = photo_image
                    gt_rgb = gt_image
                    log_chroma_weight = pix_weight if use_weighted_l1 else None
                    if viewpoint_cam.gt_alpha_mask is not None:
                        alpha_small = viewpoint_cam.gt_alpha_mask.to(dtype=image.dtype)
                        log_chroma_weight = alpha_small if log_chroma_weight is None else (log_chroma_weight * alpha_small)

                min_intensity = float(getattr(opt, "log_chroma_min_intensity", 0.05))
                intensity_mask = (gt_rgb.mean(dim=0, keepdim=True) >= min_intensity).to(dtype=image.dtype)
                log_chroma_weight = intensity_mask if log_chroma_weight is None else (log_chroma_weight * intensity_mask)

                if float(log_chroma_weight.sum().item()) > 1e-6:
                    base_term, grad_term = _compute_log_chromaticity_terms(
                        pred_rgb,
                        gt_rgb,
                        eps=float(getattr(opt, "log_chroma_eps", 0.01)),
                        weight=log_chroma_weight,
                    )
                    log_chroma_loss = float(getattr(opt, "lambda_log_chromaticity", 0.0)) * base_term
                    log_chroma_grad_loss = float(getattr(opt, "lambda_log_chroma_grad", 0.0)) * grad_term

        sobolev_loss = torch.tensor(0.0, device=image.device)
        use_sobolev = bool(getattr(opt, "use_sobolev_photo", False)) and iteration >= int(getattr(opt, "sobolev_start_iter", 2000))
        if use_sobolev:
            sds = max(1, int(getattr(opt, "sobolev_downsample", 2)))
            if sds > 1:
                pred_s = F.avg_pool2d(image.unsqueeze(0), kernel_size=sds, stride=sds).squeeze(0)
                gt_s = F.avg_pool2d(gt_image.unsqueeze(0), kernel_size=sds, stride=sds).squeeze(0)
            else:
                pred_s = image
                gt_s = gt_image
            pred_dx = pred_s[:, :, 1:] - pred_s[:, :, :-1]
            pred_dy = pred_s[:, 1:, :] - pred_s[:, :-1, :]
            gt_dx = gt_s[:, :, 1:] - gt_s[:, :, :-1]
            gt_dy = gt_s[:, 1:, :] - gt_s[:, :-1, :]
            grad_l1 = 0.5 * (torch.abs(pred_dx - gt_dx).mean() + torch.abs(pred_dy - gt_dy).mean())
            sobolev_loss = float(getattr(opt, "lambda_sobolev_grad", 0.05)) * grad_l1

        # Directional Total Variation (DTV): enforce image gradients to align with view-space normals
        dtv_loss = torch.tensor(0.0, device=image.device)
        if bool(getattr(opt, "use_dtv", False)) and float(getattr(opt, "lambda_dtv", 0.0)) > 0.0:
            lambda_dtv = float(getattr(opt, "lambda_dtv", 0.0))
            decay_iter = max(1, int(getattr(opt, "dtv_decay_iter", opt.iterations)))
            decay_scale = max(0.0, 1.0 - iteration / float(decay_iter))
            if decay_scale > 0.0:
                # simple finite differences (align shapes)
                gx = image[:, :, 1:] - image[:, :, :-1]      # [3,H,W-1]
                gy = image[:, 1:, :] - image[:, :-1, :]      # [3,H-1,W]
                gx = F.pad(gx, (0, 1, 0, 0))                  # -> [3,H,W]
                gy = F.pad(gy, (0, 0, 0, 1))                  # -> [3,H,W]
                # view-space normal projected to image plane
                n_view = render_pkg["rend_normal_view"]
                n_xy = n_view[:2]
                n_xy = F.normalize(n_xy, dim=0, eps=1e-6)
                # gradient magnitude and direction
                g = torch.stack([gx, gy], dim=0)  # [2,C,H,W] but C=3; we average channels
                g = g.mean(dim=1)  # [2,H,W]
                g_norm = F.normalize(g, dim=0, eps=1e-6)
                g_par = (g_norm * n_xy).sum(dim=0, keepdim=True) * n_xy
                g_orth = g_norm - g_par
                dtv_map = torch.abs(g_orth).sum(dim=0, keepdim=True)
                if bool(getattr(opt, "dtv_use_alpha", False)) and "rend_alpha" in render_pkg:
                    dtv_map = dtv_map * render_pkg["rend_alpha"]
                dtv_loss = lambda_dtv * decay_scale * dtv_map.mean()

        # Local manifold consistency: keep neighbors near each Gaussian's tangent plane.
        manifold_loss = torch.tensor(0.0, device=image.device)
        if bool(getattr(opt, "use_manifold_loss", False)) and float(getattr(opt, "lambda_manifold", 0.0)) > 0.0:
            if iteration % max(1, int(getattr(opt, "manifold_interval", 10))) == 0:
                xyz_all = gaussians.get_xyz
                normals_all = build_rotation(gaussians.get_rotation)[:, :, 2]
                mmax = min(int(getattr(opt, "manifold_max_points", 8000)), xyz_all.shape[0])
                if mmax > 1:
                    perm = torch.randperm(xyz_all.shape[0], device=xyz_all.device)[:mmax]
                    xyz = xyz_all[perm]
                    normals = normals_all[perm]
                    knn = max(2, int(getattr(opt, "manifold_knn", 12)))
                    k = min(knn, xyz.shape[0]-1)
                    dmat = torch.cdist(xyz, xyz)
                    idx = torch.topk(dmat, k=k+1, largest=False).indices[:, 1:]  # exclude self
                    neigh = xyz[idx]                      # [M, k, 3]
                    base = xyz.unsqueeze(1)               # [M, 1, 3]
                    nvec = normals.unsqueeze(1)           # [M, 1, 3]
                    proj = torch.sum(nvec * (neigh - base), dim=-1)  # [M, k]
                    manifold_loss = float(getattr(opt, "lambda_manifold", 0.0)) * (proj ** 2).mean()

        symmetry_loss = torch.tensor(0.0, device=image.device)
        symmetry_end_iter = int(getattr(opt, "symmetry_end_iter", 24000))
        symmetry_active = (
            symmetry_enabled
            and iteration >= int(getattr(opt, "symmetry_start_iter", 4000))
            and (symmetry_end_iter <= 0 or iteration <= symmetry_end_iter)
            and (iteration % max(1, int(getattr(opt, "symmetry_interval", 12))) == 0)
        )
        if symmetry_active:
            if symmetry_axis_idx is None:
                symmetry_axis_idx, symmetry_plane_offset, symmetry_plane_score = _estimate_symmetry_plane(
                    gaussians.get_xyz.detach(),
                    opt,
                    scene.cameras_extent,
                )
                axis_names = ["x", "y", "z"]
                score_msg = "inf" if symmetry_plane_score == float("inf") else f"{symmetry_plane_score:.4f}"
                print(
                    f"\n[SYMMETRY] axis={axis_names[symmetry_axis_idx]} "
                    f"offset={symmetry_plane_offset:.5f} score={score_msg}"
                )
            symmetry_loss = _compute_symmetry_loss(
                gaussians,
                symmetry_axis_idx,
                symmetry_plane_offset,
                scene.cameras_extent,
                opt,
            )

        # Quadratic surface regularization (only after warm-up).
        quad_reg_loss = torch.tensor(0.0, device=image.device)
        if bool(getattr(opt, "use_quad", False)) and float(getattr(opt, "lambda_quad_reg", 0.0)) > 0.0 and iteration >= quad_start_iter:
            quad_tensor = gaussians.get_quad if hasattr(gaussians, "get_quad") else None
            if quad_tensor is not None:
                quad_reg_loss = float(getattr(opt, "lambda_quad_reg", 0.0)) * (quad_tensor ** 2).mean()

        use_reflective_loss = bool(getattr(opt, "use_reflective_loss", False))
        use_piml_reflective = bool(getattr(opt, "use_piml_reflective", False))
        use_any_reflective = use_reflective_loss or use_piml_reflective
        refl_interval = max(1, int(getattr(opt, "reflective_loss_interval", 2)))
        compute_refl_now = (iteration % refl_interval == 0)
        ds = max(1, int(getattr(opt, "reflective_downsample", 2)))
        phys_gate_iter = int(getattr(opt, "phys_enable_after_iter", 16000))
        phys_gate_loss = float(getattr(opt, "phys_enable_loss_thresh", 0.045))
        physics_enabled = use_any_reflective and (iteration >= phys_gate_iter) and (loss.detach().item() <= phys_gate_loss)

        # Observational bias: detect reflective-like regions from low saturation + high luminance.
        reflective_loss = 0.0
        reflective_mask = None
        if use_any_reflective and iteration >= getattr(opt, "reflective_start_iter", 3000) and compute_refl_now and physics_enabled:
            if ds > 1:
                gt_small = F.avg_pool2d(gt_image.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
                image_small = F.avg_pool2d(image.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
            else:
                gt_small = gt_image
                image_small = image

            gt_max, _ = gt_small.max(dim=0, keepdim=True)
            gt_min, _ = gt_small.min(dim=0, keepdim=True)
            saturation = gt_max - gt_min
            luma = 0.299 * gt_small[0:1] + 0.587 * gt_small[1:2] + 0.114 * gt_small[2:3]
            refl_mask = ((saturation < getattr(opt, "reflective_sat_thresh", 0.12)) &
                         (luma > getattr(opt, "reflective_luma_thresh", 0.55))).float()
            if viewpoint_cam.gt_alpha_mask is not None:
                alpha_mask = (viewpoint_cam.gt_alpha_mask > 0.5).float()
                if ds > 1:
                    alpha_mask = F.avg_pool2d(alpha_mask.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
                    alpha_mask = (alpha_mask > 0.5).float()
                refl_mask = refl_mask * alpha_mask
            denom = refl_mask.sum() * 3.0 + 1e-6
            refl_l1 = (torch.abs(image_small - gt_small) * refl_mask).sum() / denom
            reflective_loss = getattr(opt, "lambda_reflective", 0.15) * refl_l1
            reflective_mask = refl_mask

        # regularization
        # Annealing: Decay regularization weights to 0 towards the end of training if requested
        anneal_factor = 1.0
        if hasattr(opt, 'anneal_regularization') and opt.anneal_regularization:
            # Start annealing at 20k, finish at 30k
            anneal_start = 20000
            if iteration > anneal_start:
                progress = (iteration - anneal_start) / (opt.iterations - anneal_start)
                anneal_factor = max(0.0, 1.0 - progress)

        lambda_normal = (opt.lambda_normal * anneal_factor) if iteration > 7000 else 0.0
        lambda_dist = (opt.lambda_dist * anneal_factor) if iteration > 3000 else 0.0
        
        # Apply monocular supervision only within the specified range
        use_mono = iteration <= opt.mono_until_iter
        lambda_depth = opt.lambda_depth if (iteration > 3000 and use_mono) else 0.0
        lambda_normal_mono = opt.lambda_normal_mono if (iteration > 7000 and use_mono) else 0.0

        if strict_two_stage and iteration >= refine_start_iter and getattr(opt, 'stage2_disable_geometry_loss', True):
            lambda_normal = 0.0
            lambda_dist = 0.0
            lambda_depth = 0.0
            lambda_normal_mono = 0.0

        # Optional distortion pulse schedule:
        # keep tiny distortion influence but only activate it periodically.
        if lambda_dist > 0:
            pulse_interval = int(getattr(opt, "dist_pulse_interval", 0))
            if pulse_interval > 1:
                pulse_start = int(getattr(opt, "dist_pulse_start_iter", 3000))
                pulse_end = int(getattr(opt, "dist_pulse_end_iter", opt.iterations))
                pulse_scale = float(getattr(opt, "dist_pulse_multiplier", 1.0))
                in_window = (iteration >= pulse_start) and (iteration <= pulse_end)
                pulse_on = in_window and (iteration % pulse_interval == 0)
                if pulse_on:
                    lambda_dist = lambda_dist * pulse_scale
                else:
                    lambda_dist = 0.0

        rend_dist = render_pkg["rend_dist"]
        rend_normal  = render_pkg['rend_normal']
        rend_normal_view = render_pkg['rend_normal_view']
        surf_normal = render_pkg['surf_normal']
        surf_depth = render_pkg['surf_depth']
        use_igr_lite = bool(getattr(opt, "use_igr_lite", False)) and iteration >= int(getattr(opt, "igr_start_iter", 7000))
        igr_ds = max(1, int(getattr(opt, "igr_downsample", 4)))
        curvature_gate = torch.ones_like(surf_depth)
        if use_igr_lite:
            d = surf_depth if igr_ds <= 1 else F.avg_pool2d(surf_depth.unsqueeze(0), kernel_size=igr_ds, stride=igr_ds).squeeze(0)
            dxx = torch.abs(d[:, :, 2:] - 2.0 * d[:, :, 1:-1] + d[:, :, :-2])
            dyy = torch.abs(d[:, 2:, :] - 2.0 * d[:, 1:-1, :] + d[:, :-2, :])
            dxx = F.pad(dxx, (1, 1, 0, 0))
            dyy = F.pad(dyy, (0, 0, 1, 1))
            curvature = dxx + dyy
            curv_scale = curvature.detach().mean() + 1e-6
            curv_norm = curvature / curv_scale
            curvature_gate = 1.0 + float(getattr(opt, "lambda_curvature_gate", 0.5)) * torch.tanh(curv_norm)
            if igr_ds > 1:
                curvature_gate = F.interpolate(curvature_gate.unsqueeze(0), size=(surf_depth.shape[1], surf_depth.shape[2]), mode="bilinear", align_corners=False).squeeze(0)
            curvature_gate = torch.clamp(curvature_gate, min=1.0, max=2.0)
        normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
        normal_loss = lambda_normal * (normal_error * curvature_gate).mean()
        dist_loss = lambda_dist * (rend_dist).mean()
        integrability_loss = torch.tensor(0.0, device=image.device)
        if use_igr_lite:
            n_view = rend_normal_view if igr_ds <= 1 else F.avg_pool2d(rend_normal_view.unsqueeze(0), kernel_size=igr_ds, stride=igr_ds).squeeze(0)
            n_view = F.normalize(n_view, dim=0, eps=1e-6)
            nz = n_view[2:3]
            nz_safe = torch.clamp(torch.abs(nz), min=0.2)
            slope_clamp = float(getattr(opt, "igr_slope_clamp", 5.0))
            p = torch.clamp(-n_view[0:1] / nz_safe, min=-slope_clamp, max=slope_clamp)
            q = torch.clamp(-n_view[1:2] / nz_safe, min=-slope_clamp, max=slope_clamp)
            dx_q = q[:, :, 1:] - q[:, :, :-1]
            dy_p = p[:, 1:, :] - p[:, :-1, :]
            curl = torch.abs(dx_q[:, :-1, :] - dy_p[:, :, :-1])
            if viewpoint_cam.gt_alpha_mask is not None:
                if igr_ds > 1:
                    m = F.avg_pool2d(viewpoint_cam.gt_alpha_mask.unsqueeze(0), kernel_size=igr_ds, stride=igr_ds).squeeze(0)
                    mask = (m[:, :-1, :-1] > 0.5).float()
                else:
                    mask = (viewpoint_cam.gt_alpha_mask[:, :-1, :-1] > 0.5).float()
            else:
                mask = torch.ones_like(curl)
            integrability_loss = float(getattr(opt, "lambda_integrability", 0.01)) * (curl * mask).sum() / (mask.sum() + 1e-6)

        # Physics-informed reflective constraints (tri-bias):
        # 1) Observational bias: reflective_mask (above)
        # 2) Inductive bias: Fresnel weighting from rendered view-space normal
        # 3) Learning bias: ramp-up schedule between reflective_start_iter and reflective_full_iter
        phys_reflective_loss = 0.0
        if (use_piml_reflective and physics_enabled and
            iteration >= getattr(opt, "reflective_start_iter", 3000) and reflective_mask is not None):
            if ds > 1:
                n_view = F.avg_pool2d(rend_normal_view.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
                pred_small = F.avg_pool2d(image.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
                gt_small = F.avg_pool2d(gt_image.unsqueeze(0), kernel_size=ds, stride=ds).squeeze(0)
            else:
                n_view = rend_normal_view
                pred_small = image
                gt_small = gt_image
            n_view = torch.nn.functional.normalize(n_view, dim=0, eps=1e-6)
            n_dot_v = torch.clamp(torch.abs(n_view[2:3]), 0.0, 1.0)
            fresnel = (1.0 - n_dot_v) ** 5
            if getattr(opt, "phys_detach_fresnel", True):
                fresnel = fresnel.detach()

            gt_luma = 0.299 * gt_small[0:1] + 0.587 * gt_small[1:2] + 0.114 * gt_small[2:3]
            pred_luma = 0.299 * pred_small[0:1] + 0.587 * pred_small[1:2] + 0.114 * pred_small[2:3]
            gt_sat = gt_small.max(dim=0, keepdim=True)[0] - gt_small.min(dim=0, keepdim=True)[0]
            pred_sat = pred_small.max(dim=0, keepdim=True)[0] - pred_small.min(dim=0, keepdim=True)[0]

            fresnel_mask = reflective_mask * (0.35 + 0.65 * fresnel)
            denom_ref = reflective_mask.sum() + 1e-6
            denom_fres = fresnel_mask.sum() + 1e-6

            sat_consistency = (torch.abs(pred_sat - gt_sat) * reflective_mask).sum() / denom_ref
            luma_consistency = (torch.abs(pred_luma - gt_luma) * fresnel_mask).sum() / denom_fres
            achromatic_prior = (pred_sat * fresnel_mask).sum() / denom_fres

            ramp_start = int(getattr(opt, "reflective_start_iter", 3000))
            ramp_end = int(getattr(opt, "reflective_full_iter", 7000))
            if ramp_end <= ramp_start:
                ramp = 1.0
            else:
                ramp = min(1.0, max(0.0, (iteration - ramp_start) / float(ramp_end - ramp_start)))

            phys_reflective_loss = ramp * (
                getattr(opt, "lambda_phys_sat", 0.06) * sat_consistency +
                getattr(opt, "lambda_phys_luma", 0.06) * luma_consistency +
                getattr(opt, "lambda_phys_achro", 0.03) * achromatic_prior
            )

        # depth loss
        depth_loss = 0.0
        if lambda_depth > 0:
            gt_depth = viewpoint_cam.depth
            if gt_depth is not None:
                valid_mask = (gt_depth > 0) & (surf_depth > 0)
                if viewpoint_cam.gt_alpha_mask is not None:
                    valid_mask = valid_mask & (viewpoint_cam.gt_alpha_mask > 0.5)
                if valid_mask.sum() > 10:
                    if paper_clean_mode:
                        depth_loss = lambda_depth * torch.abs(surf_depth[valid_mask] - gt_depth[valid_mask]).mean()
                    else:
                        # Scale+shift aligned robust depth supervision.
                        gt_valid = gt_depth[valid_mask]
                        surf_valid = surf_depth[valid_mask]
                        gt_std, gt_mean = torch.std_mean(gt_valid)
                        surf_std, surf_mean = torch.std_mean(surf_valid)
                        gt_std = torch.clamp(gt_std, min=1e-6)
                        scale = surf_std / gt_std
                        shift = surf_mean - scale * gt_mean
                        aligned_gt_depth = scale * gt_depth + shift
                        l1_depth = torch.abs(surf_depth[valid_mask] - aligned_gt_depth[valid_mask]).mean()
                        surf_depth_flat = surf_valid.view(-1)
                        gt_depth_flat = gt_valid.view(-1)
                        vx = surf_depth_flat - torch.mean(surf_depth_flat)
                        vy = gt_depth_flat - torch.mean(gt_depth_flat)
                        correlation = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-6)
                        si_depth = 1.0 - correlation
                        depth_loss = lambda_depth * (0.8 * l1_depth + 0.2 * si_depth)
                if use_igr_lite and valid_mask.sum() > 10:
                    depth_gate = curvature_gate[valid_mask].mean()
                    depth_loss = depth_loss * depth_gate

        # mono normal loss with Curvature Guidance
        normal_mono_loss = 0.0
        if lambda_normal_mono > 0:
            gt_normal = viewpoint_cam.normal
            if gt_normal is not None:
                if paper_clean_mode:
                    valid_mask = torch.ones_like(gt_normal[:1], dtype=torch.bool)
                    if viewpoint_cam.gt_alpha_mask is not None:
                        valid_mask = viewpoint_cam.gt_alpha_mask > 0.5
                    cos_map = 1.0 - (rend_normal_view * gt_normal).sum(dim=0, keepdim=True)
                    l1_term = torch.abs(rend_normal_view - gt_normal)
                    normal_mono_loss = lambda_normal_mono * (l1_term[valid_mask.expand_as(l1_term)].mean() + cos_map[valid_mask].mean())
                else:
                    # Curvature/uncertainty weighted normal supervision (experimental path).
                    gt_image_grad_x = torch.abs(gt_image[:, :, :-1] - gt_image[:, :, 1:])
                    gt_image_grad_y = torch.abs(gt_image[:, :-1, :] - gt_image[:, 1:, :])
                    gt_image_grad_x = torch.nn.functional.pad(gt_image_grad_x, (0, 1, 0, 0))
                    gt_image_grad_y = torch.nn.functional.pad(gt_image_grad_y, (0, 0, 0, 1))
                    gt_image_grad = (gt_image_grad_x + gt_image_grad_y).mean(dim=0, keepdim=True)
                    uncertainty_map = torch.sigmoid(rend_dist.detach())
                    confidence_weight = torch.exp(-gt_image_grad) * (1.0 - uncertainty_map)
                    if viewpoint_cam.gt_alpha_mask is not None:
                        confidence_weight = confidence_weight * viewpoint_cam.gt_alpha_mask
                    normal_grad_x = torch.abs(gt_normal[:, :, :-1] - gt_normal[:, :, 1:])
                    normal_grad_y = torch.abs(gt_normal[:, :-1, :] - gt_normal[:, 1:, :])
                    normal_grad_x = torch.nn.functional.pad(normal_grad_x, (0, 1, 0, 0))
                    normal_grad_y = torch.nn.functional.pad(normal_grad_y, (0, 0, 0, 1))
                    curvature_weight = 1.0 + torch.tanh((normal_grad_x + normal_grad_y).mean(dim=0, keepdim=True))
                    l1_term = (confidence_weight * curvature_weight * torch.abs(rend_normal_view - gt_normal)).mean()
                    cosine_term = (confidence_weight * curvature_weight * (1.0 - (rend_normal_view * gt_normal).sum(dim=0, keepdim=True))).mean()
                    normal_mono_loss = lambda_normal_mono * (l1_term + cosine_term)

        # Gated-residual regularization (new method)
        gate_sparse_loss = 0.0
        residual_l2_loss = 0.0
        spec_chroma_loss = 0.0
        spec_sparse_loss = 0.0
        sg_roughness_reg_loss = 0.0
        material_sparse_loss = 0.0
        material_smooth_loss = 0.0
        camera_exposure_loss = 0.0
        mvpc_terms = {
            "photo": torch.tensor(0.0, device=image.device),
            "depth": torch.tensor(0.0, device=image.device),
            "cycle": torch.tensor(0.0, device=image.device),
            "total": torch.tensor(0.0, device=image.device),
        }
        if hasattr(opt, "lambda_gate_sparsity") and opt.lambda_gate_sparsity > 0:
            gate_sparse_loss = opt.lambda_gate_sparsity * render_pkg["residual_gate_mean"]
        if hasattr(opt, "lambda_residual_l2") and opt.lambda_residual_l2 > 0:
            residual_l2_loss = opt.lambda_residual_l2 * render_pkg["residual_l2"]
        if hasattr(opt, "lambda_spec_chroma") and opt.lambda_spec_chroma > 0:
            spec_chroma_loss = opt.lambda_spec_chroma * render_pkg["spec_chroma"]
        if hasattr(opt, "lambda_spec_sparse") and opt.lambda_spec_sparse > 0:
            spec_sparse_loss = opt.lambda_spec_sparse * render_pkg["spec_coeff_mean"]
        if hasattr(opt, "lambda_sg_roughness_reg") and opt.lambda_sg_roughness_reg > 0:
            rough_target = float(getattr(opt, "sg_roughness_target", 0.35))
            rough_mean = render_pkg["spec_roughness_mean"]
            rough_sq_mean = render_pkg["spec_roughness_sq_mean"]
            sg_roughness_reg_loss = opt.lambda_sg_roughness_reg * (rough_sq_mean - 2.0 * rough_target * rough_mean + rough_target * rough_target)
        if bool(getattr(opt, "use_material_sg", False)):
            if float(getattr(opt, "lambda_material_sparse", 0.0)) > 0.0:
                material_sparse_loss = float(getattr(opt, "lambda_material_sparse", 0.0)) * gaussians.get_material_coeff.mean()
            if float(getattr(opt, "lambda_material_smooth", 0.0)) > 0.0:
                material_smooth_loss = float(getattr(opt, "lambda_material_smooth", 0.0)) * (
                    ((gaussians.get_material_roughness - 0.35) ** 2).mean() +
                    ((gaussians.get_material_f0 - 0.06) ** 2).mean()
                )
        if (
            bool(getattr(opt, "use_camera_exposure", False))
            and gaussians.camera_exposure is not None
            and iteration >= int(getattr(opt, "camera_exposure_start_iter", 0))
        ):
            if float(getattr(opt, "lambda_camera_exposure", 0.0)) > 0.0:
                camera_exposure_loss = float(getattr(opt, "lambda_camera_exposure", 0.0)) * (gaussians.camera_exposure ** 2).mean()
        if (
            bool(getattr(opt, "use_mvpc", False))
            and len(mvpc_neighbors_by_uid) > 0
            and iteration >= int(getattr(opt, "mvpc_start_iter", 12000))
            and (iteration % max(1, int(getattr(opt, "mvpc_interval", 2))) == 0)
        ):
            mvpc_terms = _compute_mvpc_loss(
                viewpoint_cam=viewpoint_cam,
                pred_image=image,
                surf_depth=surf_depth,
                train_cam_by_uid=train_cam_by_uid,
                neighbors_by_uid=mvpc_neighbors_by_uid,
                gaussians=gaussians,
                pipe=pipe,
                background=background,
                iteration=iteration,
                render_fn=render,
                opt=opt,
            )
        mvpc_loss = mvpc_terms["total"]

        # loss
        # Decoupled Densification and Optimization Strategy
        # 1. Standard backward for optimizer (Total Loss)
        specular_field_loss = specular_field_sparse_loss + specular_field_tv_loss
        total_loss = loss + teacher_loss + exposure_aligned_loss + confidence_tail_loss + ngf_loss + pde_loss + ordinal_loss + retinex_loss + chroma_loss + color_ray_loss + color_ray_parallel_loss + log_chroma_loss + log_chroma_grad_loss + sobolev_loss + dist_loss + normal_loss + depth_loss + normal_mono_loss + gate_sparse_loss + residual_l2_loss + spec_chroma_loss + spec_sparse_loss + sg_roughness_reg_loss + material_sparse_loss + material_smooth_loss + camera_exposure_loss + reflective_loss + phys_reflective_loss + mvpc_loss + integrability_loss + dtv_loss + quad_reg_loss + manifold_loss + symmetry_loss + specular_field_loss
        total_loss.backward()
        
        # 2. Capture gradients for densification
        # We use the total gradient as the base.
        # To boost geometry influence on densification without affecting optimization,
        # we can't easily separate them without retain_graph=True (which causes OOM).
        
        # However, we can use a trick:
        # Since we want to densify where geometry error is high, and geometry error is dominated by depth/normal loss,
        # we can just use the total gradient. But since lambda_depth is small (0.001), its contribution to gradient is small.
        
        # Alternative: We can manually scale up the gradient of viewspace_points coming from geometry loss?
        # No, that requires hooking into the backward pass.
        
        # Let's use the "Ghost Gradient" approach but only periodically to save compute.
        # But add_densification_stats is called every iteration.
        
        # Let's revert to the simplest effective strategy:
        # Just use total gradient. The "Adaptive Density Control" in gaussian_model.py
        # will take max(rgb_grad, geo_grad). Since we can't get geo_grad separately without OOM,
        # we will pass None for geo_grad, and the model will fall back to using just the input gradient.
        
        # BUT, to make "Adaptive" meaningful, we need to boost the gradient magnitude if geometry error is high.
        # We can do this by checking the error map directly!
        # If error > threshold, we artificially boost the gradient of corresponding points.
        # This is hard to map back to points without rasterizer support.
        
        # So, we will stick to using total_loss.backward().
        # And we will rely on the fact that even small lambda produces *some* gradient.
        # Maybe we can increase lambda slightly?
        
        pass

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * total_loss.item() + 0.6 * ema_loss_for_log
            ema_dist_for_log = 0.4 * dist_loss.item() + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log
            gate_item = gate_sparse_loss.item() if torch.is_tensor(gate_sparse_loss) else float(gate_sparse_loss)
            res_l2_item = residual_l2_loss.item() if torch.is_tensor(residual_l2_loss) else float(residual_l2_loss)
            spec_chroma_item = spec_chroma_loss.item() if torch.is_tensor(spec_chroma_loss) else float(spec_chroma_loss)
            spec_sparse_item = spec_sparse_loss.item() if torch.is_tensor(spec_sparse_loss) else float(spec_sparse_loss)
            sg_roughness_reg_item = sg_roughness_reg_loss.item() if torch.is_tensor(sg_roughness_reg_loss) else float(sg_roughness_reg_loss)
            ema_gate_for_log = 0.4 * gate_item + 0.6 * ema_gate_for_log
            ema_res_l2_for_log = 0.4 * res_l2_item + 0.6 * ema_res_l2_for_log
            ema_spec_chroma_for_log = 0.4 * spec_chroma_item + 0.6 * ema_spec_chroma_for_log
            ema_spec_sparse_for_log = 0.4 * spec_sparse_item + 0.6 * ema_spec_sparse_for_log
            ema_sg_roughness_reg_for_log = 0.4 * sg_roughness_reg_item + 0.6 * ema_sg_roughness_reg_for_log
            refl_item = reflective_loss.item() if torch.is_tensor(reflective_loss) else float(reflective_loss)
            phys_item = phys_reflective_loss.item() if torch.is_tensor(phys_reflective_loss) else float(phys_reflective_loss)
            mvpc_item = mvpc_loss.item() if torch.is_tensor(mvpc_loss) else float(mvpc_loss)
            mvpc_photo_item = mvpc_terms["photo"].item() if torch.is_tensor(mvpc_terms["photo"]) else float(mvpc_terms["photo"])
            mvpc_depth_item = mvpc_terms["depth"].item() if torch.is_tensor(mvpc_terms["depth"]) else float(mvpc_terms["depth"])
            mvpc_cycle_item = mvpc_terms["cycle"].item() if torch.is_tensor(mvpc_terms["cycle"]) else float(mvpc_terms["cycle"])
            igr_item = integrability_loss.item() if torch.is_tensor(integrability_loss) else float(integrability_loss)
            sobolev_item = sobolev_loss.item() if torch.is_tensor(sobolev_loss) else float(sobolev_loss)
            quad_item = quad_reg_loss.item() if torch.is_tensor(quad_reg_loss) else float(quad_reg_loss)
            manifold_item = manifold_loss.item() if torch.is_tensor(manifold_loss) else float(manifold_loss)
            symmetry_item = symmetry_loss.item() if torch.is_tensor(symmetry_loss) else float(symmetry_loss)
            chroma_item = chroma_loss.item() if torch.is_tensor(chroma_loss) else float(chroma_loss)
            color_ray_item = color_ray_loss.item() if torch.is_tensor(color_ray_loss) else float(color_ray_loss)
            color_ray_parallel_item = color_ray_parallel_loss.item() if torch.is_tensor(color_ray_parallel_loss) else float(color_ray_parallel_loss)
            log_chroma_item = log_chroma_loss.item() if torch.is_tensor(log_chroma_loss) else float(log_chroma_loss)
            log_chroma_grad_item = log_chroma_grad_loss.item() if torch.is_tensor(log_chroma_grad_loss) else float(log_chroma_grad_loss)
            specfield_item = specular_field_loss.item() if torch.is_tensor(specular_field_loss) else float(specular_field_loss)
            ngf_item = ngf_loss.item() if torch.is_tensor(ngf_loss) else float(ngf_loss)
            pde_item = pde_loss.item() if torch.is_tensor(pde_loss) else float(pde_loss)
            ordinal_item = ordinal_loss.item() if torch.is_tensor(ordinal_loss) else float(ordinal_loss)
            retinex_item = retinex_loss.item() if torch.is_tensor(retinex_loss) else float(retinex_loss)
            exposure_aligned_item = exposure_aligned_loss.item() if torch.is_tensor(exposure_aligned_loss) else float(exposure_aligned_loss)
            confidence_tail_item = confidence_tail_loss.item() if torch.is_tensor(confidence_tail_loss) else float(confidence_tail_loss)
            teacher_item = teacher_loss.item() if torch.is_tensor(teacher_loss) else float(teacher_loss)
            ema_phys_for_log = 0.4 * phys_item + 0.6 * ema_phys_for_log
            ema_mvpc_for_log = 0.4 * mvpc_item + 0.6 * ema_mvpc_for_log
            ema_mvpc_photo_for_log = 0.4 * mvpc_photo_item + 0.6 * ema_mvpc_photo_for_log
            ema_mvpc_depth_for_log = 0.4 * mvpc_depth_item + 0.6 * ema_mvpc_depth_for_log
            ema_mvpc_cycle_for_log = 0.4 * mvpc_cycle_item + 0.6 * ema_mvpc_cycle_for_log
            ema_igr_for_log = 0.4 * igr_item + 0.6 * ema_igr_for_log
            ema_sobolev_for_log = 0.4 * sobolev_item + 0.6 * ema_sobolev_for_log
            ema_quad_for_log = 0.4 * quad_item + 0.6 * ema_quad_for_log
            ema_manifold_for_log = 0.4 * manifold_item + 0.6 * ema_manifold_for_log
            ema_symmetry_for_log = 0.4 * symmetry_item + 0.6 * ema_symmetry_for_log
            ema_chroma_for_log = 0.4 * chroma_item + 0.6 * ema_chroma_for_log
            ema_color_ray_for_log = 0.4 * color_ray_item + 0.6 * ema_color_ray_for_log
            ema_color_ray_parallel_for_log = 0.4 * color_ray_parallel_item + 0.6 * ema_color_ray_parallel_for_log
            ema_log_chroma_for_log = 0.4 * log_chroma_item + 0.6 * ema_log_chroma_for_log
            ema_log_chroma_grad_for_log = 0.4 * log_chroma_grad_item + 0.6 * ema_log_chroma_grad_for_log
            ema_specfield_for_log = 0.4 * specfield_item + 0.6 * ema_specfield_for_log
            ema_ngf_for_log = 0.4 * ngf_item + 0.6 * ema_ngf_for_log
            ema_pde_for_log = 0.4 * pde_item + 0.6 * ema_pde_for_log
            ema_ordinal_for_log = 0.4 * ordinal_item + 0.6 * ema_ordinal_for_log
            ema_retinex_for_log = 0.4 * retinex_item + 0.6 * ema_retinex_for_log
            ema_exposure_aligned_for_log = 0.4 * exposure_aligned_item + 0.6 * ema_exposure_aligned_for_log
            ema_confidence_tail_for_log = 0.4 * confidence_tail_item + 0.6 * ema_confidence_tail_for_log
            ema_teacher_for_log = 0.4 * teacher_item + 0.6 * ema_teacher_for_log


            dist_for_display = 0.0 if abs(ema_dist_for_log) < 1e-20 else ema_dist_for_log
            should_log_progress = (iteration % progress_log_interval == 0) or (iteration == int(opt.iterations))
            if should_log_progress:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "distort": f"{dist_for_display:.3e}",
                    "normal": f"{ema_normal_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                if lambda_depth > 0:
                    loss_dict["depth"] = f"{depth_loss.item():.{5}f}"
                if lambda_normal_mono > 0:
                    loss_dict["normal_mono"] = f"{normal_mono_loss.item():.{5}f}"
                if hasattr(opt, "lambda_gate_sparsity") and opt.lambda_gate_sparsity > 0:
                    loss_dict["gate"] = f"{ema_gate_for_log:.{5}f}"
                if hasattr(opt, "lambda_residual_l2") and opt.lambda_residual_l2 > 0:
                    loss_dict["res_l2"] = f"{ema_res_l2_for_log:.{5}f}"
                if hasattr(opt, "lambda_spec_chroma") and opt.lambda_spec_chroma > 0:
                    loss_dict["spec_ch"] = f"{ema_spec_chroma_for_log:.{5}f}"
                if hasattr(opt, "lambda_spec_sparse") and opt.lambda_spec_sparse > 0:
                    loss_dict["spec_sp"] = f"{ema_spec_sparse_for_log:.{5}f}"
                if hasattr(opt, "lambda_sg_roughness_reg") and opt.lambda_sg_roughness_reg > 0:
                    loss_dict["sgr"] = f"{ema_sg_roughness_reg_for_log:.{5}f}"
                    loss_dict["sgrm"] = f"{float(render_pkg['spec_roughness_mean'].item()):.3f}"
                if use_reflective_loss and iteration >= getattr(opt, "reflective_start_iter", 3000):
                    loss_dict["refl"] = f"{refl_item:.{5}f}"
                if use_piml_reflective and iteration >= getattr(opt, "reflective_start_iter", 3000):
                    loss_dict["phys"] = f"{ema_phys_for_log:.{5}f}"
                if bool(getattr(opt, "use_mvpc", False)) and iteration >= int(getattr(opt, "mvpc_start_iter", 12000)):
                    loss_dict["mvpc"] = f"{ema_mvpc_for_log:.{5}f}"
                    loss_dict["mvpc_p"] = f"{ema_mvpc_photo_for_log:.{5}f}"
                    loss_dict["mvpc_d"] = f"{ema_mvpc_depth_for_log:.{5}f}"
                    loss_dict["mvpc_c"] = f"{ema_mvpc_cycle_for_log:.{5}f}"
                if use_igr_lite:
                    loss_dict["igr"] = f"{ema_igr_for_log:.{5}f}"
                if use_sobolev:
                    loss_dict["sob"] = f"{ema_sobolev_for_log:.{5}f}"
                if bool(getattr(opt, "use_ngf_photo", False)) and float(getattr(opt, "lambda_ngf", 0.0)) > 0.0 and iteration >= int(getattr(opt, "ngf_start_iter", 2000)):
                    loss_dict["ngf"] = f"{ema_ngf_for_log:.{5}f}"
                if (
                    bool(getattr(opt, "use_exposure_aligned_photo", False))
                    and float(getattr(opt, "lambda_exposure_aligned", 0.0)) > 0.0
                    and iteration >= int(getattr(opt, "exposure_aligned_start_iter", 0))
                    and (
                        int(getattr(opt, "exposure_aligned_end_iter", 18000)) <= 0
                        or iteration < int(getattr(opt, "exposure_aligned_end_iter", 18000))
                    )
                ):
                    loss_dict["eal"] = f"{ema_exposure_aligned_for_log:.{5}f}"
                    loss_dict["easc"] = f"{exposure_aligned_scale_for_log:.3f}"
                if (
                    bool(getattr(opt, "use_confidence_invariant_tail", False))
                    and (
                        float(getattr(opt, "lambda_confidence_tail_photo", 0.0)) > 0.0
                        or float(getattr(opt, "lambda_confidence_tail_chroma", 0.0)) > 0.0
                    )
                    and iteration >= int(getattr(opt, "confidence_tail_start_iter", 25001))
                    and (
                        int(getattr(opt, "confidence_tail_end_iter", 30000)) <= 0
                        or iteration <= int(getattr(opt, "confidence_tail_end_iter", 30000))
                    )
                ):
                    loss_dict["cit"] = f"{ema_confidence_tail_for_log:.{5}f}"
                    loss_dict["cita"] = f"{confidence_tail_alpha_for_log:.3f}"
                    loss_dict["cits"] = f"{confidence_tail_scale_for_log:.3f}"
                    loss_dict["citw"] = f"{confidence_tail_conf_mean_for_log:.3f}"
                if bool(getattr(opt, "use_neural_pde", False)) and iteration >= int(getattr(opt, "pde_start_iter", 3000)):
                    loss_dict["pde"] = f"{ema_pde_for_log:.{5}f}"
                    loss_dict["pdeg"] = f"{pde_cond_mean_for_log:.3f}"
                    loss_dict["pdea"] = f"{pde_alpha_for_log:.3f}"
                if bool(getattr(opt, "use_confidence_focus", False)) and float(getattr(opt, "confidence_focus_beta", 0.0)) > 0.0:
                    focus_start = int(getattr(opt, "confidence_focus_start_iter", 25001))
                    focus_end = int(getattr(opt, "confidence_focus_end_iter", 30000))
                    if iteration >= focus_start and (focus_end <= 0 or iteration <= focus_end):
                        loss_dict["cfoc"] = f"{confidence_focus_mean_for_log:.3f}"
                if (
                    bool(getattr(opt, "use_ordinal_consensus", False))
                    and float(getattr(opt, "lambda_ordinal", 0.0)) > 0.0
                    and iteration >= int(getattr(opt, "ordinal_start_iter", 2000))
                    and (
                        int(getattr(opt, "ordinal_end_iter", 0)) <= 0
                        or iteration <= int(getattr(opt, "ordinal_end_iter", 0))
                    )
                ):
                    loss_dict["ord"] = f"{ema_ordinal_for_log:.{5}f}"
                    loss_dict["oconf"] = f"{ordinal_conf_mean_for_log:.3f}"
                if bool(getattr(opt, "use_retinex_consensus", False)) and (
                    float(getattr(opt, "lambda_retinex_base", 0.0)) > 0.0 or float(getattr(opt, "lambda_retinex_detail", 0.0)) > 0.0
                ) and iteration >= int(getattr(opt, "retinex_start_iter", 2000)):
                    loss_dict["retx"] = f"{ema_retinex_for_log:.{5}f}"
                    loss_dict["rconf"] = f"{retinex_conf_mean_for_log:.3f}"
                if bool(getattr(opt, "use_dichromatic_projection", False)) and iteration >= int(getattr(opt, "dichro_start_iter", 3000)):
                    loss_dict["dconf"] = f"{dichro_conf_mean_for_log:.3f}"
                if bool(getattr(opt, "use_quad", False)) and float(getattr(opt, "lambda_quad_reg", 0.0)) > 0.0 and iteration >= quad_start_iter:
                    loss_dict["quad"] = f"{ema_quad_for_log:.{5}f}"
                if bool(getattr(opt, "use_manifold_loss", False)) and float(getattr(opt, "lambda_manifold", 0.0)) > 0.0:
                    loss_dict["mani"] = f"{ema_manifold_for_log:.{5}f}"
                if symmetry_enabled and iteration >= int(getattr(opt, "symmetry_start_iter", 4000)):
                    loss_dict["sym"] = f"{ema_symmetry_for_log:.{5}f}"
                if (
                    teacher_enabled
                    and iteration >= int(getattr(opt, "teacher_start_iter", 2500))
                    and (
                        int(getattr(opt, "teacher_end_iter", 18000)) <= 0
                        or iteration <= int(getattr(opt, "teacher_end_iter", 18000))
                    )
                ):
                    loss_dict["tch"] = f"{ema_teacher_for_log:.{5}f}"
                    loss_dict["tchw"] = f"{teacher_weight_mean_for_log:.3f}"
                if bool(getattr(opt, "use_chromaticity_loss", False)) and float(getattr(opt, "lambda_chromaticity", 0.0)) > 0.0 and iteration >= int(getattr(opt, "chromaticity_start_iter", 4000)):
                    loss_dict["chrom"] = f"{ema_chroma_for_log:.{5}f}"
                if (
                    bool(getattr(opt, "use_color_ray_loss", False))
                    and (
                        float(getattr(opt, "lambda_color_ray_orth", 0.0)) > 0.0
                        or float(getattr(opt, "lambda_color_ray_parallel", 0.0)) > 0.0
                    )
                    and iteration >= int(getattr(opt, "color_ray_start_iter", 3000))
                ):
                    loss_dict["rayo"] = f"{ema_color_ray_for_log:.{5}f}"
                    if float(getattr(opt, "lambda_color_ray_parallel", 0.0)) > 0.0:
                        loss_dict["rayp"] = f"{ema_color_ray_parallel_for_log:.{5}f}"
                if (
                    bool(getattr(opt, "use_log_chromaticity_loss", False))
                    and (
                        float(getattr(opt, "lambda_log_chromaticity", 0.0)) > 0.0
                        or float(getattr(opt, "lambda_log_chroma_grad", 0.0)) > 0.0
                    )
                    and iteration >= int(getattr(opt, "log_chroma_start_iter", 3000))
                ):
                    loss_dict["lch"] = f"{ema_log_chroma_for_log:.{5}f}"
                    loss_dict["lgr"] = f"{ema_log_chroma_grad_for_log:.{5}f}"
                if (
                    (bool(getattr(opt, "use_specular_field", False)) and iteration >= int(getattr(opt, "specular_field_start_iter", 4000)))
                    or (bool(getattr(opt, "use_em_specular_field", False)) and iteration >= int(getattr(opt, "em_specular_start_iter", 4000)))
                ):
                    loss_dict["sfld"] = f"{ema_specfield_for_log:.{5}f}"
                    loss_dict["sfm"] = f"{specular_field_mean_for_log:.{3}f}"
                if bool(getattr(opt, "use_em_specular_field", False)) and iteration >= int(getattr(opt, "em_specular_start_iter", 4000)):
                    loss_dict["sfa"] = f"{em_specular_alpha_for_log:.{3}f}"
                if bool(getattr(opt, "use_trimmed_photo", False)):
                    loss_dict["keep"] = f"{trim_keep_mean_for_log:.3f}"
                if bool(getattr(opt, "use_specular_suppression", False)) and iteration >= int(getattr(opt, "specular_start_iter", 4000)):
                    loss_dict["specW"] = f"{specular_weight_mean_for_log:.{3}f}"
                progress_bar.set_postfix(loss_dict)
                progress_bar.update(iteration - last_progress_update_iter)
                last_progress_update_iter = iteration
            if debug_log_f is not None and debug_interval > 0 and iteration % debug_interval == 0:
                if torch.cuda.is_available():
                    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                    reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
                    max_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
                else:
                    alloc_gb = reserved_gb = max_reserved_gb = 0.0
                stage_tag = "S2" if stage2_started else "S1"
                iter_ms = float(iter_start.elapsed_time(iter_end))
                log_line = (
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"iter={iteration}/{opt.iterations} stage={stage_tag} "
                    f"Loss={ema_loss_for_log:.5f} distort={dist_for_display:.3e} normal={ema_normal_for_log:.5f} "
                    f"Points={len(gaussians.get_xyz)} "
                    f"focus_active={int(focus_active_for_log)} auto_focus={int(auto_focus_active_for_log)} "
                    f"auto_mask_mean={auto_mask_mean_for_log:.3f} pix_w_mean={pix_weight_mean_for_log:.3f} "
                    f"trim_keep_mean={trim_keep_mean_for_log:.3f} "
                    f"ordinal_conf_mean={ordinal_conf_mean_for_log:.3f} "
                    f"ordinal_weight_mean={ordinal_weight_mean_for_log:.3f} "
                    f"retinex_conf_mean={retinex_conf_mean_for_log:.3f} "
                    f"retinex_detail_mean={retinex_detail_mean_for_log:.3f} "
                    f"dichro_conf_mean={dichro_conf_mean_for_log:.3f} "
                    f"spec_field_mean={specular_field_mean_for_log:.3f} "
                    f"spec_field_alpha={em_specular_alpha_for_log:.3f} "
                    f"pde_cond_mean={pde_cond_mean_for_log:.3f} "
                    f"pde_delta_mean={pde_delta_mean_for_log:.3f} "
                    f"pde_alpha={pde_alpha_for_log:.3f} "
                    f"teacher_weight_mean={teacher_weight_mean_for_log:.3f} "
                    f"spec_w_mean={specular_weight_mean_for_log:.3f} "
                    f"lambda_dist={lambda_dist:.3e} lambda_normal={lambda_normal:.3e} "
                    f"lambda_depth={lambda_depth:.3e} lambda_normal_mono={lambda_normal_mono:.3e} "
                    f"iter_ms={iter_ms:.2f} "
                    f"alloc_GB={alloc_gb:.2f} reserved_GB={reserved_gb:.2f} max_reserved_GB={max_reserved_gb:.2f}\n"
                )
                debug_log_f.write(log_line)
                debug_log_f.flush()
            if iteration == opt.iterations:
                progress_bar.close()
                if debug_log_f is not None:
                    debug_log_f.write(f"=== Training Debug End {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                    debug_log_f.flush()
                    debug_log_f.close()
                    debug_log_f = None

            cache_interval = int(getattr(opt, "empty_cache_interval", 0))
            if cache_interval > 0 and iteration % cache_interval == 0:
                torch.cuda.empty_cache()

            # Log and save
            if tb_writer is not None:
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/gate_sparse_loss', ema_gate_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/residual_l2_loss', ema_res_l2_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/spec_chroma_loss', ema_spec_chroma_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/spec_sparse_loss', ema_spec_sparse_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/sg_roughness_reg_loss', ema_sg_roughness_reg_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/sg_roughness_mean', float(render_pkg["spec_roughness_mean"].item()), iteration)
                tb_writer.add_scalar('train_loss_patches/phys_reflective_loss', ema_phys_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/mvpc_loss', ema_mvpc_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/mvpc_photo_loss', ema_mvpc_photo_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/mvpc_depth_loss', ema_mvpc_depth_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/mvpc_cycle_loss', ema_mvpc_cycle_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/integrability_loss', ema_igr_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/sobolev_grad_loss', ema_sobolev_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/ngf_loss', ema_ngf_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/exposure_aligned_loss', ema_exposure_aligned_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/exposure_aligned_scale', exposure_aligned_scale_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/confidence_invariant_tail_loss', ema_confidence_tail_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/confidence_invariant_tail_alpha', confidence_tail_alpha_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/confidence_invariant_tail_scale', confidence_tail_scale_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/confidence_invariant_tail_confidence', confidence_tail_conf_mean_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/confidence_invariant_tail_invariant_weight', confidence_tail_inv_mean_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/pde_loss', ema_pde_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/pde_cond_mean', pde_cond_mean_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/pde_delta_mean', pde_delta_mean_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/pde_alpha', pde_alpha_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/ordinal_loss', ema_ordinal_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/retinex_loss', ema_retinex_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/teacher_loss', ema_teacher_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/teacher_weight_mean', teacher_weight_mean_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/quad_reg_loss', ema_quad_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/manifold_loss', ema_manifold_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/symmetry_loss', ema_symmetry_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/chromaticity_loss', ema_chroma_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/color_ray_orth_loss', ema_color_ray_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/color_ray_parallel_loss', ema_color_ray_parallel_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/log_chromaticity_loss', ema_log_chroma_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/log_chromaticity_grad_loss', ema_log_chroma_grad_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/specular_field_loss', ema_specfield_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/specular_field_mean', specular_field_mean_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/specular_weight_mean', specular_weight_mean_for_log, iteration)

            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background), current_iteration=iteration)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)


            # Densification
            if iteration < effective_densify_until:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    stop_points = int(getattr(opt, "densify_stop_points", 0))
                    if stop_points > 0 and gaussians.get_xyz.shape[0] >= stop_points:
                        # Keep existing Gaussians and optimizer state intact; just stop adding new points.
                        pass
                    else:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        point_budget = 0
                        max_new_points = 0
                        max_new_points_cfg = int(getattr(opt, "max_new_points_per_densify", 0))
                        max_new_points_start = int(getattr(opt, "max_new_points_start_iter", 0))
                        if max_new_points_cfg > 0 and iteration >= max_new_points_start:
                            max_new_points = max_new_points_cfg
                        if hasattr(opt, "max_points_budget") and opt.max_points_budget > 0:
                            budget_start = int(getattr(opt, "point_budget_start_iter", 0))
                            if iteration >= budget_start:
                                point_budget = int(opt.max_points_budget)
                        gaussians.densify_and_prune(
                            opt.densify_grad_threshold,
                            opt.opacity_cull,
                            scene.cameras_extent,
                            size_threshold,
                            max_points_budget=point_budget,
                            max_new_points_per_densify=max_new_points,
                        )
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
                    # 閲嶇疆涓嶉€忔槑搴﹀悗娓呯悊鍐呭瓨

            # Optimizer step
            if iteration < opt.iterations:
                # Late Start: Freeze MLP in the first 15000 steps
                if hasattr(opt, 'late_start') and opt.late_start and iteration < 15000:
                    for group in gaussians.optimizer.param_groups:
                        if group["name"] in ["color_network"]:
                            for p in group["params"]:
                                if p.grad is not None:
                                    p.grad = None

                # Final Boost: Freeze MLP in the last 2000 steps to let SH overfit residuals
                if hasattr(opt, 'final_boost') and opt.final_boost and iteration > opt.iterations - 2000:
                    # Zero out gradients for MLP parameters manually before step
                    for group in gaussians.optimizer.param_groups:
                        if group["name"] in ["color_network", "appearance"]:
                            for p in group["params"]:
                                if p.grad is not None:
                                    p.grad = None
                
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

                if bool(getattr(opt, "use_em_specular_field", False)) and iteration >= int(getattr(opt, "em_specular_start_iter", 4000)):
                    em_interval = max(1, int(getattr(opt, "em_specular_interval", 1)))
                    stop_iter = int(getattr(opt, "em_specular_stop_iter", opt.iterations))
                    if iteration % em_interval == 0 and iteration < stop_iter:
                        spec_uid = str(getattr(viewpoint_cam, "uid", -1))
                        if spec_uid in em_specular_field_maps:
                            _em_update_specular_field(
                                em_specular_field_maps[spec_uid],
                                gt_image.detach(),
                                image.detach(),
                                step=float(getattr(opt, "em_specular_step", 0.2)),
                                max_value=float(getattr(opt, "em_specular_max", 0.75)),
                                smooth_weight=float(getattr(opt, "lambda_em_specular_smooth", 0.15)),
                                sparse_weight=float(getattr(opt, "lambda_em_specular_sparse", 0.002)),
                                gray_weight=float(getattr(opt, "lambda_em_specular_gray", 0.05)),
                                alpha_mask=viewpoint_cam.gt_alpha_mask if getattr(viewpoint_cam, "gt_alpha_mask", None) is not None else None,
                            )

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

        with torch.no_grad():        
            if network_gui.conn == None:
                network_gui.try_connect(dataset.render_items)
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, do_training, keep_alive, scaling_modifer, render_mode = network_gui.receive()
                    if custom_cam != None:
                        render_pkg = render(custom_cam, gaussians, pipe, background, scaling_modifer, iteration=iteration)
                        net_image = render_net_image(render_pkg, dataset.render_items, render_mode, custom_cam)
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    metrics_dict = {
                        "#": gaussians.get_opacity.shape[0],
                        "loss": ema_loss_for_log
                        # Add more metrics as needed
                    }
                    # Send the data
                    network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
                    if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                        break
                except Exception as e:
                    # raise e
                    network_gui.conn = None

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if getattr(args, "disable_tensorboard", False):
        print("Tensorboard disabled by flag")
    elif TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

@torch.no_grad()
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, current_iteration=30000):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/reg_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs, iteration=current_iteration)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0).to("cuda")
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        from utils.general_utils import colormap
                        depth = render_pkg["surf_depth"]
                        norm = depth.max()
                        depth = depth / norm
                        depth = colormap(depth.cpu().numpy()[0], cmap='turbo')
                        tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)

                        try:
                            rend_alpha = render_pkg['rend_alpha']
                            rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                            surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except:
                            pass

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)

                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--disable_gui', action='store_true', default=False)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--disable_tensorboard", action="store_true", help="Disable TensorBoard logging for speed")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--resume_iteration", type=int, default=0)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Limit GPU memory usage to avoid OOM on WSL2

    # Start GUI server, configure and run training
    if not args.disable_gui:
        gui_ready = network_gui.init(args.ip, args.port)
        if not gui_ready:
            print(f"[WARN] GUI port {args.port} is busy; continuing without GUI.")
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.resume_iteration)

    # All done
    print("\nTraining complete.")
