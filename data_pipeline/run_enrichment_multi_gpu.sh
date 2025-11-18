#!/usr/bin/env bash
set -euo pipefail

PY="/home/ubuntu/data_pipeline/.venv/bin/python"
SCRIPT="/home/ubuntu/data_pipeline/face_feature_enrichment.py"
SHARDS_DIR="/home/ubuntu/data_pipeline/sfw_metadata"
DATASET_ROOT="/storage/dataset_output/id"
OUT_DIR="/home/ubuntu/data_pipeline/face_sfw_metadata"
DB=""
NUM_APPS=5
NUM_GPUS=8

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) PY="$2"; shift 2;;
    --script) SCRIPT="$2"; shift 2;;
    --shards-dir) SHARDS_DIR="$2"; shift 2;;
    --dataset-root) DATASET_ROOT="$2"; shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --db|--resume-db) DB="$2"; shift 2;;
    --num-apps) NUM_APPS="$2"; shift 2;;
    --num-gpus) NUM_GPUS="$2"; shift 2;;
    -h|--help)
      grep '^#' "$0" | sed -e 's/^# \{0,1\}//'; exit 0;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

if [[ -z "$PY" || -z "$SCRIPT" || -z "$SHARDS_DIR" || -z "$DATASET_ROOT" ]]; then
  echo "Missing required args. See --help"; exit 1
fi

mapfile -t SHARDS < <(ls -1 "${SHARDS_DIR}"/manifest-*.parquet)
if [[ ${#SHARDS[@]} -eq 0 ]]; then
  echo "No manifest-*.parquet found in ${SHARDS_DIR}"; exit 1
fi

echo "Launching on ${NUM_GPUS} GPU(s) with NUM_APPS=${NUM_APPS} per process"

for GPU in $(seq 0 $((NUM_GPUS-1))); do
(
  for i in "${!SHARDS[@]}"; do
    if (( i % NUM_GPUS == GPU )); then
      echo "[gpu:${GPU}] shard:${SHARDS[$i]}"
      CUDA_VISIBLE_DEVICES=${GPU} \
      "${PY}" "${SCRIPT}" \
        --shard "${SHARDS[$i]}" \
        --dataset-root "${DATASET_ROOT}" \
        --device 0 \
        --num-apps "${NUM_APPS}" \
        --no-summary \
        --out-dir "${OUT_DIR}" \
        ${DB:+--resume-db "${DB}"}
    fi
  done
) &
done
wait

echo "All GPU workers finished."


