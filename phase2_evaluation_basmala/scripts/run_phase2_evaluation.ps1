# Usage (repo root, venv active): .\scripts\run_phase2_evaluation.ps1 -CaptionBaseline outputs\runs\X -CaptionTuned outputs\runs\Y -ColorModels "V3=outputs\colorization\v3\best.pt","V4=outputs\colorization\v4\best.pt"
param(
  [Parameter(Mandatory=$true)][string]$CaptionBaseline,
  [string]$CaptionTuned = "",
  [Parameter(Mandatory=$true)][string[]]$ColorModels,
  [string]$Split = "test"
)
$runs = @("baseline=$CaptionBaseline")
if ($CaptionTuned) { $runs += "tuned=$CaptionTuned" }
python -m pytest tests/test_caption_metrics.py tests/test_colorization_metrics.py tests/test_phase2_benchmark.py -q
python -m src.evaluation.phase2_cli caption --run $runs --split $Split --with-retrieval --gallery --output outputs/evaluation/caption
python -m src.evaluation.phase2_cli colorization --model $ColorModels --split $Split --output outputs/evaluation/colorization
python -m src.evaluation.phase2_cli report --caption-dir outputs/evaluation/caption --colorization-dir outputs/evaluation/colorization --output reports/phase2_evaluation_section.md
