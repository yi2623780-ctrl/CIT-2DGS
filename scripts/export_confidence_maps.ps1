param(
  [Parameter(Mandatory = $true)]
  [string]$ModelPath,
  [string]$OutputPath = "",
  [ValidateSet("train", "test")]
  [string]$Split = "test",
  [int]$Iteration = -1,
  [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

if (-not $OutputPath) {
  $OutputPath = Join-Path $ModelPath "confidence_maps"
}

Push-Location $RepoRoot
try {
  & $Python export_cit_confidence_maps.py `
    -m $ModelPath `
    --iteration $Iteration `
    --split $Split `
    --output $OutputPath `
    --downsample 8 `
    --residual_sigma 0.02 `
    --spec_strength 0.45 `
    --conf_min 0.10 `
    --highlight_kernel 9 `
    --quiet

  if ($LASTEXITCODE -ne 0) {
    throw "Confidence-map export failed with exit code $LASTEXITCODE"
  }
}
finally {
  Pop-Location
}

