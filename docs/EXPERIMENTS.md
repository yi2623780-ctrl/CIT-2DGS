# Experiment commands

This file records clean command templates for the main CIT-2DGS experiments. Replace dataset and output paths as needed.

## Main CIT-2DGS training

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_cit2dgs_aircraft.ps1 `
  -DataPath data/Aircraft_67 `
  -OutputPath output/cit2dgs_aircraft_1600 `
  -Resolution 1600 `
  -Iterations 30000
```

## Weighted-RGB control

The weighted-RGB control uses the same confidence estimator but disables the auxiliary chromaticity term:

```powershell
python run_confidence_stage2_clean.py `
  --dataset data/Aircraft_67 `
  --output output/weighted_rgb_control `
  --resolution 1600 `
  --iterations 30000 `
  --confidence_tail_chroma 0.0 `
  --extra_train_args --confidence_tail_cue_mode full
```

## Cue ablations

Use `--confidence_tail_cue_mode` to switch the confidence cues:

```powershell
python run_confidence_stage2_clean.py --dataset data/Aircraft_67 --output output/cue_residual --resolution 1600 --extra_train_args --confidence_tail_cue_mode residual
python run_confidence_stage2_clean.py --dataset data/Aircraft_67 --output output/cue_residual_saturation --resolution 1600 --extra_train_args --confidence_tail_cue_mode residual_saturation
python run_confidence_stage2_clean.py --dataset data/Aircraft_67 --output output/cue_residual_highlight --resolution 1600 --extra_train_args --confidence_tail_cue_mode residual_highlight
python run_confidence_stage2_clean.py --dataset data/Aircraft_67 --output output/cue_full --resolution 1600 --extra_train_args --confidence_tail_cue_mode full
```

## Rendering and metrics

```powershell
powershell -ExecutionPolicy Bypass -File scripts/render_and_evaluate.ps1 `
  -ModelPath output/cit2dgs_aircraft_1600 `
  -Resolution 1600
```

## Confidence-map export

```powershell
powershell -ExecutionPolicy Bypass -File scripts/export_confidence_maps.ps1 `
  -ModelPath output/cit2dgs_aircraft_1600 `
  -OutputPath output/cit2dgs_aircraft_1600/confidence_maps `
  -Split test
```

