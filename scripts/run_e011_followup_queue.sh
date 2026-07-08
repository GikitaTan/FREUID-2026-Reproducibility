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
  configs/e011_head_edgenext_base_text_convnext_10ep_halfval.yaml \
  e011_head_edgenext_base_text_convnext_10ep_halfval_v1

run_one \
  configs/e011_allpatch_edgenext_base_512_10ep_halfval.yaml \
  e011_allpatch_edgenext_base_512_10ep_halfval_v1

run_one \
  configs/e011_convnext_noisypool_max_10ep_halfval.yaml \
  e011_convnext_noisypool_max_10ep_halfval_v1
