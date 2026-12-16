#!/usr/bin/env bash
# Usage: SPLIT=val OUTPUT_DIR=outputs/evaluation/new_session phase2_evaluation_basmala/scripts/run_phase2_evaluation.sh CAPTION_BASELINE_DIR CAPTION_TUNED_DIR "V3=path.pt" ["V4=path.pt" ...]
set -euo pipefail
[[ -f src/cli.py ]] || { echo "Run from the project root" >&2; exit 1; }
[[ ${SPLIT:-} == val || ${SPLIT:-} == test ]] || { echo "Set SPLIT explicitly" >&2; exit 1; }
[[ -n ${OUTPUT_DIR:-} && ! -e "$OUTPUT_DIR" ]] || { echo "Set a fresh OUTPUT_DIR" >&2; exit 1; }
base="$1"; tuned="$2"; shift 2
python -m pytest tests/test_caption_metrics.py tests/test_colorization_metrics.py tests/test_phase2_benchmark.py -q
python -m src.evaluation.phase2_cli caption --run "baseline=$base" "tuned=$tuned" --split "$SPLIT" --with-retrieval --gallery --output "$OUTPUT_DIR/caption"
python -m src.evaluation.phase2_cli colorization --model "$@" --split "$SPLIT" --output "$OUTPUT_DIR/colorization"
python -m src.evaluation.phase2_cli report --caption-dir "$OUTPUT_DIR/caption" --colorization-dir "$OUTPUT_DIR/colorization" --output "$OUTPUT_DIR/phase2_evaluation_section.md"
