#!/usr/bin/env bash
set -euo pipefail

run_dir="outputs/runs/e034_e023_type_conditioned_affine_5ep_halfval_v1"
summary="$run_dir/predictions/checkpoint_summary.csv"

while true; do
  if [[ -f "$summary" ]] && [[ $(find "$run_dir/checkpoints/steps" -maxdepth 1 -name '*.pt' | wc -l) -eq 10 ]]; then
    .venv/bin/python -m src.finalize_e034_type_conditioned --run-dir "$run_dir"
    exit 0
  fi
  sleep 60
done
