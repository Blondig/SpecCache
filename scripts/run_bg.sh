#!/usr/bin/env bash
# Run SpecCache in the background, detached from the shell.
#
#   ./scripts/run_bg.sh                       # 2wikimqa, 200 samples
#   ./scripts/run_bg.sh hotpotqa 200
#   DATASETS="2wikimqa hotpotqa musique" ./scripts/run_bg.sh
#
# Environment:
#   MODEL       target model path
#   SPEC_MODEL  speculative model path
#   GPUS        CUDA_VISIBLE_DEVICES  (default 2,3)
#   SPEC_DEVICE speculative device    (default cuda:1; use cuda:0 if GPUS has one entry)
#   RATIO       recompute ratio       (default 0.15)

set -euo pipefail

MODEL="${MODEL:-/data0/d00808955/models/Qwen3-8B}"
SPEC_MODEL="${SPEC_MODEL:-/data0/xgchen/models/Qwen3-0.6B}"
GPUS="${GPUS:-2,3}"
RATIO="${RATIO:-0.15}"
SIZE="${2:-200}"
DATASETS="${DATASETS:-${1:-2wikimqa}}"
CACHE_DIR="${CACHE_DIR:-cache/speccache-common}"

# One visible GPU means the speculative model must share cuda:0.
if [[ "${GPUS}" == *,* ]]; then
  SPEC_DEVICE="${SPEC_DEVICE:-cuda:1}"
else
  SPEC_DEVICE="${SPEC_DEVICE:-cuda:0}"
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"
mkdir -p logs

STAMP="$(date +%Y%m%d_%H%M%S)"
RUNLOG="logs/speccache_${STAMP}.log"
PIDFILE="logs/speccache_${STAMP}.pid"

{
  echo "# started   : $(date -Is)"
  echo "# model     : ${MODEL}"
  echo "# spec_model: ${SPEC_MODEL}  on ${SPEC_DEVICE}"
  echo "# gpus      : ${GPUS}"
  echo "# datasets  : ${DATASETS}   size=${SIZE}  ratio=${RATIO}"
  echo "# cache_dir : ${CACHE_DIR}"
  echo
} > "${RUNLOG}"

# setsid detaches from the terminal's process group, so the SGLang subprocesses
# survive a disconnect and can all be killed together later.
setsid nohup bash -c '
  set -u
  for ds in '"${DATASETS}"'; do
    echo "===== $(date -Is)  dataset=${ds} ====="
    CUDA_VISIBLE_DEVICES='"${GPUS}"' \
    python speccache/sglang_speccache_ssd.py \
      --model '"${MODEL}"' \
      --spec_model '"${SPEC_MODEL}"' \
      --spec_device '"${SPEC_DEVICE}"' \
      --data_dir data --dataset "${ds}" \
      --baseline speccache --size '"${SIZE}"' \
      --ratio '"${RATIO}"' \
      --cache_dir '"${CACHE_DIR}"' \
      --log_samples
    echo "===== $(date -Is)  dataset=${ds} exit=$? ====="
  done
  echo "# finished  : $(date -Is)"
' >> "${RUNLOG}" 2>&1 &

echo $! > "${PIDFILE}"

cat <<EOF
started in background
  pid   : $(cat "${PIDFILE}")   (process group)
  log   : ${RUNLOG}

follow      : tail -f ${RUNLOG}
progress    : grep -c SAMPLE_RESULT ${RUNLOG}
result line : grep -P '^\S+\t\S+\tspeccache\t' ${RUNLOG}
stop        : kill -- -\$(cat ${PIDFILE})
EOF
