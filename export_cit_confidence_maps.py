import json
import os
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from train import _compute_diffuse_confidence
from utils.general_utils import safe_state


def _to_rgb_uint8(image):
    array = image.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return np.round(array * 255.0).astype(np.uint8)


def _resize_map(value, height, width):
    return F.interpolate(
        value.unsqueeze(0),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def _save_map(value, output_stem, cmap_name, display_max=None):
    array = value.detach().squeeze(0).cpu().numpy().astype(np.float32)
    np.save(str(output_stem) + ".npy", array)

    if display_max is None:
        normalized = np.clip(array, 0.0, 1.0)
    else:
        normalized = np.clip(array / max(float(display_max), 1e-8), 0.0, 1.0)

    gray = np.round(normalized * 255.0).astype(np.uint8)
    Image.fromarray(gray).save(str(output_stem) + "_gray.png")

    cmap = matplotlib.colormaps[cmap_name]
    heat = np.round(cmap(normalized)[..., :3] * 255.0).astype(np.uint8)
    Image.fromarray(heat).save(str(output_stem) + "_heat.png")

    return {
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def export_maps(dataset, pipe, args):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    cameras = scene.getTestCameras() if args.split == "test" else scene.getTrainCameras()
    selected = set(args.indices) if args.indices else set(range(len(cameras)))

    bg_color = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for index, viewpoint in enumerate(cameras):
            if index not in selected:
                continue

            render_pkg = render(
                viewpoint,
                gaussians,
                pipe,
                background,
                iteration=scene.loaded_iter,
            )
            prediction = render_pkg["render"].clamp(0.0, 1.0)
            ground_truth = viewpoint.original_image[:3].cuda().clamp(0.0, 1.0)
            height, width = ground_truth.shape[-2:]

            ds = max(1, int(args.downsample))
            if ds > 1:
                pred_small = F.avg_pool2d(
                    prediction.unsqueeze(0), kernel_size=ds, stride=ds
                ).squeeze(0)
                gt_small = F.avg_pool2d(
                    ground_truth.unsqueeze(0), kernel_size=ds, stride=ds
                ).squeeze(0)
            else:
                pred_small = prediction
                gt_small = ground_truth

            numerator = (pred_small * gt_small).sum()
            denominator = (pred_small * pred_small).sum()
            scale = torch.clamp(
                numerator / (denominator + 1e-6),
                min=float(args.min_scale),
                max=float(args.max_scale),
            )
            aligned = torch.clamp(pred_small * scale, 0.0, 1.0)
            components = _compute_diffuse_confidence(
                aligned,
                gt_small,
                residual_sigma=float(args.residual_sigma),
                spec_strength=float(args.spec_strength),
                min_conf=float(args.conf_min),
                highlight_kernel=int(args.highlight_kernel),
                cue_mode=args.cue_mode,
                return_components=True,
            )
            components["risk"] = 1.0 - components["confidence"]

            image_name = Path(str(viewpoint.image_name)).stem
            view_dir = output_root / f"{index:05d}_{image_name}"
            view_dir.mkdir(parents=True, exist_ok=True)

            Image.fromarray(_to_rgb_uint8(prediction)).save(
                view_dir / "render.png"
            )
            Image.fromarray(_to_rgb_uint8(ground_truth)).save(
                view_dir / "gt.png"
            )
            aligned_full = _resize_map(aligned, height, width)
            Image.fromarray(_to_rgb_uint8(aligned_full)).save(
                view_dir / "exposure_aligned_render.png"
            )

            stats = {}
            for key in (
                "residual",
                "residual_confidence",
                "saturation",
                "low_saturation",
                "highlight",
                "specular_penalty",
                "confidence",
                "risk",
            ):
                full_map = _resize_map(components[key], height, width)
                display_max = args.residual_display_max if key == "residual" else None
                cmap = "inferno" if key in {"residual", "highlight", "specular_penalty", "risk"} else "viridis"
                stats[key] = _save_map(
                    full_map,
                    view_dir / key,
                    cmap_name=cmap,
                    display_max=display_max,
                )

            metadata = {
                "view_index": index,
                "image_name": str(viewpoint.image_name),
                "split": args.split,
                "iteration": int(scene.loaded_iter),
                "exposure_scale": float(scale.item()),
                "parameters": {
                    "downsample": ds,
                    "residual_sigma": float(args.residual_sigma),
                    "spec_strength": float(args.spec_strength),
                    "conf_min": float(args.conf_min),
                    "highlight_kernel": int(args.highlight_kernel),
                    "cue_mode": args.cue_mode,
                    "min_scale": float(args.min_scale),
                    "max_scale": float(args.max_scale),
                },
                "statistics": stats,
            }
            (view_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            print(f"Exported confidence maps: {view_dir}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Export real CIT confidence cue maps")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--indices", nargs="*", type=int, default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--downsample", type=int, default=8)
    parser.add_argument("--residual_sigma", type=float, default=0.02)
    parser.add_argument("--spec_strength", type=float, default=0.45)
    parser.add_argument("--conf_min", type=float, default=0.10)
    parser.add_argument("--highlight_kernel", type=int, default=9)
    parser.add_argument(
        "--cue_mode",
        choices=["residual", "residual_saturation", "residual_highlight", "full"],
        default="full",
    )
    parser.add_argument("--min_scale", type=float, default=0.85)
    parser.add_argument("--max_scale", type=float, default=1.18)
    parser.add_argument("--residual_display_max", type=float, default=0.10)
    parser.add_argument("--quiet", action="store_true")

    arguments = get_combined_args(parser)
    safe_state(arguments.quiet)
    export_maps(model.extract(arguments), pipeline.extract(arguments), arguments)
