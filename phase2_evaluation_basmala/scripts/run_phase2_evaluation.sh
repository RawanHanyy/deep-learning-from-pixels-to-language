#!/usr/bin/env bash
# Usage: scripts/run_phase2_evaluation.sh CAPTION_BASELINE_DIR CAPTION_TUNED_DIR "V3=path.pt" ["V4=path.pt" ...]
set -euo pipefail
base="$1"; tuned="$2"; shift 2
python -m pytest tests/test_caption_metrics.py tests/test_colorization_metrics.py tests/test_phase2_benchmark.py -q
python -m src.evaluation.phase2_cli caption --run "baseline=$base" "tuned=$tuned" --split test --with-retrieval --gallery --output outputs/evaluation/caption
python -m src.evaluation.phase2_cli colorization --model "$@" --split test --output outputs/evaluation/colorization
python -m src.evaluation.phase2_cli report --caption-dir outputs/evaluation/caption --colorization-dir outputs/evaluation/colorization --output reports/phase2_evaluation_section.md
