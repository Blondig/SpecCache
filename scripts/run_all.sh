#!/usr/bin/env bash
# Run every baseline on every dataset and collect the result lines.
#
#   ./scripts/run_all.sh qwen3-8b models Llama-3.2-1B-Instruct
#
# Each run prints one tab-separated line to stdout (diagnostics go to stderr),
# in the same format as QCFuse's runner, so the two can be concatenated and
# compared directly.

set -euo pipefail

MODEL="${1:-qwen3-8b}"
MODEL_DIR="${2:-models}"
SPEC_MODEL="${3:-Llama-3.2-1B-Instruct}"
SIZE="${4:-200}"
RATIO="${5:-0.15}"
SPEC_DEVICE="${6:-cuda:1}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

DATASETS=(hotpotqa 2wikimqa musique ruler_mv ruler_mq ruler_vt)
BASELINES=(fullcomp fullreuse cacheblend epic speccache)

OUT="results_${MODEL}_$(date +%Y%m%d_%H%M%S).tsv"
echo "writing results to ${OUT}" >&2

for dataset in "${DATASETS[@]}"; do
  # Build the KV cache pool once per dataset; every reuse baseline shares it.
  python speccache/sglang_speccache_ssd.py \
    --model "${MODEL}" --model_dir "${MODEL_DIR}" \
    --data_dir data --dataset "${dataset}" \
    --baseline fullreuse --size "${SIZE}" \
    --cache_dir cache/speccache --offline_only

  for baseline in "${BASELINES[@]}"; do
    echo "==> ${dataset} / ${baseline}" >&2
    python speccache/sglang_speccache_ssd.py \
      --model "${MODEL}" --model_dir "${MODEL_DIR}" \
      --spec_model "${SPEC_MODEL}" --spec_device "${SPEC_DEVICE}" \
      --data_dir data --dataset "${dataset}" \
      --baseline "${baseline}" --size "${SIZE}" \
      --ratio "${RATIO}" \
      --cache_dir cache/speccache | tee -a "${OUT}"
  done
done

echo >&2
echo "results in ${OUT}" >&2
