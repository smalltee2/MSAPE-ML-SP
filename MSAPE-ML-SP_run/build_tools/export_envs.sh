#!/usr/bin/env bash
# Write the exact package versions of the two conda environments used for the paper (run once on the development Mac).
set -euo pipefail
cd "$(dirname "$0")/.."
conda env export -n piml --no-builds > environment_ml.yml
conda env export -n bc-np126 --no-builds > environment_prep.yml
echo "written: environment_ml.yml environment_prep.yml"
