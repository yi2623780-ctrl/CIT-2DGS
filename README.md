# CIT-2DGS

This repository contains the experimental code for CIT-2DGS, a reliability-conditioned late-stage supervision strategy for reflective 2D Gaussian Splatting.

The code is organized as a clean research release. It contains the training, rendering, evaluation, confidence-map export, and reproducibility scripts needed for the main experiments. Datasets, trained checkpoints, rendered images, paper drafts, and local run logs are intentionally not included.

This implementation extends the 2D Gaussian Splatting codebase. Please see `LICENSE.md` and the licenses included in `submodules/` for upstream license terms.

## Repository layout

```text
.
├── arguments/                      # Command-line parameter definitions
├── gaussian_renderer/              # 2DGS renderer wrapper
├── scene/                          # Scene, cameras, and Gaussian model code
├── utils/                          # Losses, image metrics, geometry utilities
├── lpipsPyTorch/                   # LPIPS helper used by metrics.py
├── submodules/                     # CUDA extensions required by 2DGS
├── scripts/                        # Clean experiment entry points
├── train.py                        # Main training script with CIT options
├── render.py                       # Rendering and optional mesh extraction
├── metrics.py                      # PSNR / SSIM / LPIPS evaluation
├── export_cit_confidence_maps.py   # Export CIT confidence cue maps
└── run_confidence_stage2_clean.py  # Two-stage CIT training launcher
```

## Installation

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate surfel_splatting
```

Build the CUDA extensions:

```bash
pip install submodules/diff-surfel-rasterization
pip install submodules/simple-knn
```

The original experiments were run on NVIDIA GPUs with CUDA 11.8-compatible PyTorch. Other CUDA/PyTorch versions may work but were not used for the reported experiments.

## Dataset

Place a COLMAP-style dataset under:

```text
data/Aircraft_67
```

or pass an explicit dataset path to the scripts. The repository does not include image data or trained checkpoints.

## Quick start

Train CIT-2DGS on an Aircraft_67-style scene:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_cit2dgs_aircraft.ps1 `
  -DataPath data/Aircraft_67 `
  -OutputPath output/cit2dgs_aircraft_1600 `
  -Resolution 1600
```

Render and evaluate a trained model:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/render_and_evaluate.ps1 `
  -ModelPath output/cit2dgs_aircraft_1600 `
  -Resolution 1600
```

Export CIT confidence cue maps:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/export_confidence_maps.ps1 `
  -ModelPath output/cit2dgs_aircraft_1600 `
  -OutputPath output/cit2dgs_aircraft_1600/confidence_maps
```

More experiment variants are summarized in `docs/EXPERIMENTS.md`.

## Notes

- The release excludes local absolute paths, intermediate paper files, rendered previews, logs, and checkpoints.
- Baseline methods such as 3DGS, Ref-GS, and RGS-DR should be run from their official repositories when reproducing cross-method comparisons.
- The included scripts focus on CIT-2DGS and the ablation variants implemented in this codebase.
