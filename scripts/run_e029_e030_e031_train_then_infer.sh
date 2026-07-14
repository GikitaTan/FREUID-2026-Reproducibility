#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

run_infer_series() {
  local run_dir="$1"
  local config="$2"
  local label="$3"
  mkdir -p "$run_dir/predictions"
  local total
  total=$(find "$run_dir/checkpoints/steps" -maxdepth 1 -type f -name 'validation_*.pt' | wc -l)
  local i=0
  for src in "$run_dir"/checkpoints/steps/validation_*.pt; do
    i=$((i + 1))
    local base
    base="$(basename "$src" .pt)"
    local ckpt="$run_dir/checkpoints/${base}_infer.pt"
    local out="$run_dir/predictions/${base}_submission.csv"
    if [[ -s "$out" && -s "${out%.csv}_debug.csv" ]]; then
      echo "[$(date -Is)] INFER ${label} skip ${i}/${total} ${base}"
      continue
    fi
    rm -f "$ckpt"
    ln "$src" "$ckpt"
    echo "[$(date -Is)] INFER ${label} ${i}/${total} ${base}"
    .venv/bin/python -m src.infer --config "$config" --checkpoint "$ckpt" --output "$out"
    rm -f "$ckpt"
  done
}

run_one() {
  local config="$1"
  local run_id="$2"
  echo "[$(date -Is)] START ${run_id}"
  .venv/bin/python -m src.train --config "$config" --run-id "$run_id"
  echo "[$(date -Is)] DONE ${run_id}"
  run_infer_series "outputs/runs/${run_id}" "$config" "$run_id"
  echo "[$(date -Is)] INFER_DONE ${run_id}"
}

run_one \
  configs/e029_e023_neg_region_aux_lam01_fixed_5ep_halfval.yaml \
  e029_e023_neg_region_aux_lam01_fixed_5ep_halfval_v1

run_one \
  configs/e030_e023_soft_threshold_5ep_halfval.yaml \
  e030_e023_soft_threshold_5ep_halfval_v1

run_one \
  configs/e031_e023_weak_degrade_p25_5ep_halfval.yaml \
  e031_e023_weak_degrade_p25_5ep_halfval_v1
