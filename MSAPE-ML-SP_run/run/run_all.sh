#!/usr/bin/env bash
# Run every stage in order. Each stage is resumable, so after a stop simply run this again.
# Usage: bash run/run_all.sh [first stage, 1-5]
set -euo pipefail
cd "$(dirname "$0")"
FIRST=${1:-1}
for s in 01_download 02_preprocess 03_inputs 04_train 05_apply; do
  [ "${s:1:1}" -ge "$FIRST" ] || continue
  bash "$s.sh"
done
