#!/usr/bin/env bash
# Stage 1: download the drivers, targets and terrain (resumable; finished files are skipped).
#   MERRA-2 needs an Earthdata login in ~/.netrc; AgERA5 needs a CDS key in ~/.cdsapirc. The ETOPO 2022 DEM is
#   downloaded by hand (README). Usage: bash run/01_download.sh [merra2|gcm|targets|orog]...   (default: all)
. "$(dirname "$0")/common.sh"
WHAT=${*:-merra2 gcm targets orog}
for w in $WHAT; do case $w in
merra2)
  say "MERRA-2 (training driver)"
  "$PY_PREP" 1_download/download_merra2.py check
  "$PY_PREP" 1_download/download_merra2.py fetch --workers 8
  "$PY_PREP" 1_download/download_merra2.py build ;;
gcm)
  for g in $GCMS; do m=${g%%:*}; r=${g##*:}
    for e in historical $SCENARIOS; do
      say "$m $r $e (ESGF, eight daily fields)"
      "$PY_PREP" 1_download/download_esgf_day.py fetch --model "$m" --member "$r" --experiment "$e" \
          --vars tas tasmax tasmin pr huss psl uas vas
    done
  done ;;
targets)
  say "AgERA5 daily temperature 1981-2014 (CDS)"; "$PY_PREP" 1_download/download_agera5_cds.py
  say "CHIRPS v2.0 daily rain 1981-2014";          "$PY_PREP" 1_download/download_chirps.py --years $(seq 1981 2014) ;;
orog)
  say "surface heights of the drivers (MERRA-2 PHIS, GCM orog)"; "$PY_PREP" 1_download/download_orog.py ;;
*) echo "unknown part: $w (merra2|gcm|targets|orog)"; exit 2 ;;
esac; done
[ -f "$MSAPE_DEM" ] || echo "!! DEM $MSAPE_DEM not found - download it by hand (README, 'Terrain')"
say "stage 1 done"
