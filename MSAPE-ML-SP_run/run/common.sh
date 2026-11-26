# Sourced by every stage script: settings, namelists, run names and small helpers.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$HERE"
set -a; . config/msape.env; set +a
for v in MSAPE_DATA MSAPE_INTERMEDIATE MSAPE_RUNS MSAPE_CHIRPS MSAPE_DEM MSAPE_SCRATCH PY_ML PY_PREP GCMS SCENARIOS SEEDS; do
  [ -n "${!v:-}" ] || { echo "!! $v is not set in config/msape.env"; exit 1; }
done
[ -x "$PY_ML" ] || { echo "!! PY_ML=$PY_ML is not an executable Python"; exit 1; }
[ -x "$PY_PREP" ] || { echo "!! PY_PREP=$PY_PREP is not an executable Python"; exit 1; }
"$PY_PREP" run/render_namelists.py > /dev/null
NL_MODEL=config/generated/namelist_model.yaml
NL_PP_M2=config/generated/namelist_preprocess_merra2.yaml
NL_PP_GCM=config/generated/namelist_preprocess_gcm.yaml
DS=$MSAPE_RUNS/downscaled
MSPR=2                                    # rain maps blurred with sigma = 2 cells at application (paper, Section 2.2.10)
mkdir -p logs "$MSAPE_RUNS" "$MSAPE_SCRATCH"
export MSAPE_DATA MSAPE_INTERMEDIATE MSAPE_RUNS MSAPE_CHIRPS MSAPE_SCRATCH OMP_NUM_THREADS=${THR:-2} TF_CPP_MIN_LOG_LEVEL=2
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"

gcm_ids()   { for g in $GCMS; do echo "${g%%:*}"; done; }                           # CMIP6 source_id
gcm_dirs()  { for g in $GCMS; do echo "${g%%:*}" | tr '[:upper:]' '[:lower:]'; done; } # model folder names
sfx()       { [ "$1" = 0 ] && echo "" || echo "_s$1"; }
V7I=(); RD7=()                            # trained physics-core runs, and the same runs with the corrected rain
for s in $SEEDS; do V7I+=("physics_strict_resid2_bg_v7i$(sfx "$s")"); RD7+=("physics_strict_resid2_bg_v7i_rd7$(sfx "$s")"); done
nyears()    { [ "$1" = historical ] && echo 34 || echo 86; }                       # 1981-2014, 2015-2100
say()       { echo "=== $*  $(date '+%F %T')"; }
check_out() { "$PY_ML" 6_apply/check_outputs.py --dir "$1" --run-dir "$MSAPE_RUNS/merra2_$2" --n "$3" --map-sigma-pr $MSPR; }
