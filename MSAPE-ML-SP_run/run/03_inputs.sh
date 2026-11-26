#!/usr/bin/env bash
# Stage 3: terrain, terrain-forced vertical velocity, Kuo convective source, coarse-cell anomalies and driver surface heights.
. "$(dirname "$0")/common.sh"
say "terrain and orographic channel";   "$PY_PREP" 3_inputs/build_piml_inputs.py --config "$NL_MODEL"
say "smoothed terrain statics";         "$PY_PREP" 3_inputs/add_smooth_statics.py --terrain "$MSAPE_INTERMEDIATE/piml/terrain.nc" --sigma 5
say "driver surface heights";           "$PY_PREP" 3_inputs/build_driver_orog.py --intermediate "$MSAPE_INTERMEDIATE" --models merra2 $(gcm_dirs)
JOBS=$(mktemp); echo "merra2 historical" > "$JOBS"
for m in $(gcm_dirs); do for s in historical $SCENARIOS; do echo "$m $s" >> "$JOBS"; done; done
one() {   # one <member> <scenario>
  "$PY_ML" 3_inputs/build_convective.py --config "$NL_MODEL" --member "$1" --scenario "$2" --surface-pressure > "logs/conv_$1_$2.log" 2>&1 \
    && "$PY_ML" 3_inputs/build_block_anomalies.py --config "$NL_MODEL" --member "$1" --scenario "$2" > "logs/anom_$1_$2.log" 2>&1 \
    && echo "    $1 $2 done" || { echo "!! $1 $2 failed (logs/conv_$1_$2.log, logs/anom_$1_$2.log)"; return 1; }
}
export -f one; export PY_ML NL_MODEL
say "Kuo source and coarse-cell anomalies, $(wc -l < "$JOBS") member-scenarios"
xargs -P "${PAR:-3}" -L 1 bash -c 'one "$0" "$1"' < "$JOBS"
rm -f "$JOBS"
say "stage 3 done"
