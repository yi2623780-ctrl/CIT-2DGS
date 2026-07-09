param(
  [Parameter(Mandatory = $true)]
  [string]$ModelPath,
  [int]$Resolution = 1600,
  [int]$Iteration = 30000,
  [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Push-Location $RepoRoot
try {
  & $Python render.py -m $ModelPath -r $Resolution --iteration $Iteration --eval --skip_mesh --quiet
  if ($LASTEXITCODE -ne 0) { throw "Rendering failed with exit code $LASTEXITCODE" }

  foreach ($mode in @("train", "test")) {
    & $Python metrics.py -m $ModelPath --mode $mode
    if ($LASTEXITCODE -ne 0) { throw "Metrics failed for $mode with exit code $LASTEXITCODE" }

    $resultFile = Join-Path $ModelPath "results.json"
    $perViewFile = Join-Path $ModelPath "per_view.json"
    if (Test-Path $resultFile) {
      Copy-Item -LiteralPath $resultFile -Destination (Join-Path $ModelPath "results_$mode.json") -Force
    }
    if (Test-Path $perViewFile) {
      Copy-Item -LiteralPath $perViewFile -Destination (Join-Path $ModelPath "per_view_$mode.json") -Force
    }
  }
}
finally {
  Pop-Location
}

