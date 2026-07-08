#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

wait_for_checkpoint() {
  local run_id="$1"
  local checkpoint_path="$2"
  echo "[$(date -Is)] WAIT ${run_id} -> ${checkpoint_path}"
  while [[ ! -s "$checkpoint_path" ]]; do
    if ! pgrep -f "python -m src.train .*--run-id ${run_id}" >/dev/null; then
      echo "[$(date -Is)] ${run_id} is not running and ${checkpoint_path} is missing" >&2
      exit 1
    fi
    sleep 300
  done
  echo "[$(date -Is)] READY ${run_id}"
}

run_one() {
  local config="$1"
  local run_id="$2"
  echo "[$(date -Is)] START ${run_id}"
  .venv/bin/python -m src.train --config "$config" --run-id "$run_id"
  echo "[$(date -Is)] DONE ${run_id}"
}

wait_for_checkpoint \
  e011_typefold_mauritius_id_10ep_halfval_v1 \
  outputs/runs/e011_typefold_mauritius_id_10ep_halfval_v1/checkpoints/steps/validation_020_step_055990.pt

run_one \
  configs/e022_e011_text_multiscale_8stripe_10ep_halfval.yaml \
  e022_e011_text_multiscale_8stripe_10ep_halfval_v1

run_one \
  configs/e023_e011_two_branch_affine_noisyor_5ep_halfval.yaml \
  e023_e011_two_branch_affine_noisyor_5ep_halfval_v1
