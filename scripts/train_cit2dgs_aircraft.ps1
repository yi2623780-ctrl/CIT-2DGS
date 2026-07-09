param(
  [string]$DataPath = "data\Aircraft_67",
  [string]$OutputPath = "output\cit2dgs_aircraft_1600",
  [int]$Resolution = 1600,
  [int]$Iterations = 30000,
  [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Push-Location $RepoRoot
try {
  & $Python run_confidence_stage2_clean.py `
    --dataset $DataPath `
    --output $OutputPath `
    --resolution $Resolution `
    --iterations $Iterations `
    --checkpoint_interval 5000 `
    --progress_log_interval 3000 `
    --confidence_tail_photo 0.012 `
    --confidence_tail_chroma 0.005 `
    --confidence_tail_scale 0.001 `
    --confidence_tail_start_iter 18000 `
    --confidence_tail_ramp_end_iter 25000 `
    --confidence_tail_end_iter $Iterations `
    --late_color_start_iter 25001 `
    --extra_train_args `
      --confidence_tail_cue_mode full `
      --confidence_tail_residual_sigma 0.02 `
      --confidence_tail_spec_strength 0.45 `
      --confidence_tail_conf_min 0.10 `
      --confidence_tail_highlight_kernel 9 `
      --confidence_tail_downsample 8 `
      --confidence_tail_interval 4 `
      --use_exposure_aligned_photo `
      --lambda_exposure_aligned 0.006 `
      --exposure_aligned_start_iter 18000 `
      --exposure_aligned_end_iter 22000 `
      --exposure_aligned_interval 8 `
      --exposure_aligned_downsample 8 `
      --exposure_aligned_min_scale 0.85 `
      --exposure_aligned_max_scale 1.18 `
      --color_max_active_points 900000 `
      --color_frustum_margin 1.07

  if ($LASTEXITCODE -ne 0) {
    throw "CIT-2DGS training failed with exit code $LASTEXITCODE"
  }
}
finally {
  Pop-Location
}

