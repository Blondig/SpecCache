#!/usr/bin/env bash
# Run one (dataset, baseline) pair with per-sample logging.
#
# Mirrors the way QCFuse is driven, so the two logs line up field for field.
#
#   ./scripts/run_one.sh 2wikimqa speccache 200
#
# Environment:
#   MODEL       target model path            (required)
#   SPEC_MODEL  speculative model path       (required for --baseline speccache)
#   GPUS        CUDA_VISIBLE_DEVICES value   (default: 2)
#   SPEC_DEVICE speculative model device     (default: unset = share with target)
#   CACHE_DIR   KV cache pool                (default: cache/speccache-common)

set -euo pipefail

DATASET="${1:-2wikimqa}"
BASELINE="${2:-speccache}"
DATA_SIZE="${3:-200}"

MODEL="${MODEL:-/data0/d00808955/models/Qwen3-8B}"
SPEC_MODEL="${SPEC_MODEL:-/data0/d00808955/models/Qwen3-1.7B}"
GPUS="${GPUS:-2}"
# One pool for every reuse baseline: SpecCache's offline pass has no
# baseline-specific state, so all four share the same chunk cache and it is
# built exactly once.
CACHE_DIR="${CACHE_DIR:-cache/speccache-common}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

MODEL_TAG="$(basename "${MODEL}")"
mkdir -p logs
LOG="logs/${MODEL_TAG}_${DATASET}_${BASELINE}_${DATA_SIZE}.log"

ARGS=(
  --model "${MODEL}"
  --data_dir data
  --dataset "${DATASET}"
  --baseline "${BASELINE}"
  --size "${DATA_SIZE}"
  --cache_dir "${CACHE_DIR}"
  --log_samples
)
[[ "${BASELINE}" == "speccache" ]] && ARGS+=(--spec_model "${SPEC_MODEL}")
[[ -n "${SPEC_DEVICE:-}" ]] && ARGS+=(--spec_device "${SPEC_DEVICE}")

echo "==> ${DATASET} / ${BASELINE} / n=${DATA_SIZE} -> ${LOG}" >&2

CUDA_VISIBLE_DEVICES="${GPUS}" \
  python speccache/sglang_speccache_ssd.py "${ARGS[@]}" 2>&1 | tee "${LOG}"
