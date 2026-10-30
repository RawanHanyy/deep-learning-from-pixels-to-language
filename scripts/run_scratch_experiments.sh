#!/usr/bin/env bash
# Runs every from-scratch experiment sequentially (Colab/Kaggle T4: roughly
# 15-25 min per 60-epoch run). Stop early with Ctrl-C; finished runs are kept.
set -euo pipefail
RUNS=(scratch_residual scratch_plain scratch_residual_noaug \
      scratch_residual_conservative scratch_residual_light scratch_residual_deep)
for name in "${RUNS[@]}"; do
  if [ -f "outputs/runs/${name}/summary.json" ]; then
    echo "skip ${name}: already finished (delete outputs/runs/${name} to rerun)"; continue
  fi
  python -m src.cli train --task classification --config "configs/cls_${name}.yaml"
done
dirs=(); for name in "${RUNS[@]}"; do dirs+=("outputs/runs/${name}"); done
python -m src.cli plot --runs "${dirs[@]}" --output outputs/scratch_comparison.png
