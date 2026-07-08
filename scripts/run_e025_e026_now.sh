#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

run_one() {
  local config="$1"
  local run_id="$2"
  echo "[$(date -Is)] START ${run_id}"
  .venv/bin/python -m src.train --config "$config" --run-id "$run_id"
  echo "[$(date -Is)] DONE ${run_id}"
}

run_one \
  configs/e025_e023_portrait_grid2x2_5ep_halfval.yaml \
  e025_e023_portrait_grid2x2_5ep_halfval_v1

run_one \
  configs/e026_e023_coarse_local_residual_5ep_halfval.yaml \
  e026_e023_coarse_local_residual_5ep_halfval_v1
