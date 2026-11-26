#!/usr/bin/env bash
# Stage 2: regrid MERRA-2, the GCMs and the targets to the 0.1 deg grid, then audit every file (provenance, length, NaN).
. "$(dirname "$0")/common.sh"
say "regrid MERRA-2 and the targets";  "$PY_PREP" 2_preprocess/preprocessing.py --config "$NL_PP_M2"
say "regrid the GCMs";                  "$PY_PREP" 2_preprocess/preprocessing.py --config "$NL_PP_GCM"
say "audit"
"$PY_PREP" 2_preprocess/check_intermediates.py --intermediate "$MSAPE_INTERMEDIATE" --raw "$MSAPE_DATA/inputs/cmip6" \
    --models "merra2,$(gcm_dirs | paste -sd, -)"
n=0
for m in merra2 $(gcm_dirs); do
  sc="historical"; [ $m = merra2 ] || sc="historical $SCENARIOS"
  for s in $sc; do for v in tas tasmax tasmin pr huss psl uas vas; do
    f=$MSAPE_INTERMEDIATE/gcm_${m}_${v}_${s}_regridded.nc; [ -f "$f" ] || { echo "!! missing $f"; n=$((n + 1)); }
  done; done
done
for v in tas tasmax tasmin pr; do [ -f "$MSAPE_INTERMEDIATE/obs_${v}_regridded.nc" ] || { echo "!! missing obs_${v}_regridded.nc"; n=$((n + 1)); }; done
[ $n = 0 ] || exit 1
say "stage 2 done"
