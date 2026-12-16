# Usage (repo root, venv active): .\phase2_evaluation_basmala\scripts\run_phase2_evaluation.ps1 -Split val -OutputDir outputs/evaluation/new_session -CaptionBaseline outputs\runs\X -CaptionTuned outputs\runs\Y -ColorModels "V3=outputs\colorization\v3\best.pt","V4=outputs\colorization\v4\best.pt"
param(
  [Parameter(Mandatory=$true)][string]$CaptionBaseline,
  [string]$CaptionTuned = "",
  [Parameter(Mandatory=$true)][string[]]$ColorModels,
  [Parameter(Mandatory=$true)][ValidateSet("val","test")][string]$Split,
  [Parameter(Mandatory=$true)][string]$OutputDir
)
if (-not (Test-Path -LiteralPath 'src/cli.py')) { throw "Run from the project root" }
if (Test-Path -LiteralPath $OutputDir) { throw "Choose a fresh output directory" }
$runs = @("baseline=$CaptionBaseline")
if ($CaptionTuned) { $runs += "tuned=$CaptionTuned" }
python -m pytest tests/test_caption_metrics.py tests/test_colorization_metrics.py tests/test_phase2_benchmark.py -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m src.evaluation.phase2_cli caption --run $runs --split $Split --with-retrieval --gallery --output "$OutputDir/caption"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m src.evaluation.phase2_cli colorization --model $ColorModels --split $Split --output "$OutputDir/colorization"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m src.evaluation.phase2_cli report --caption-dir "$OutputDir/caption" --colorization-dir "$OutputDir/colorization" --output "$OutputDir/phase2_evaluation_section.md"
