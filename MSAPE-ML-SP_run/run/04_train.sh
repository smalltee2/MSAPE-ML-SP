#!/usr/bin/env bash
# Stage 4: train the physics core on MERRA-2 (one run per seed), then fit the rain correction of each run:
#   4a  train (40 epochs, 1981-2009, validation years 2010-2014)
#   4b  apply each run to MERRA-2 1981-2014 with the rain maps at sigma 2 (input of the rain refit and of mean adjustment)
#   4c  score 2010-2014 at sigma 2 (the refit checks its input against these scores)
#   4d  rain correction (paper Section 2.2.10): wet-day probability refit to 0.925 x the CHIRPS wet-day frequency, then
#       the wet-day amount quantile delta mapping -> run <name>_rd7; reference quantiles for the quantile adjustment
#   4e  apply the corrected runs to MERRA-2 1981-2014 at sigma 2 (the reference of the mean adjustment)
# Resumable: finished runs and outputs are skipped.
. "$(dirname "$0")/common.sh"
train_one() {   # train_one <seed>
  local sd=$1 name=physics_strict_resid2_bg_v7i$(sfx "$1") args=()
  [ -f "$MSAPE_RUNS/merra2_$name/final.weights.h5" ] && { echo "    trained already: $name"; return 0; }
  [ -d "$MSAPE_RUNS/merra2_$name" ] && { echo "!! $MSAPE_RUNS/merra2_$name exists without final weights - move it aside first"; return 1; }
  [ "$sd" = 0 ] || args=(--seed "$sd")
  echo "    train $name  $(date '+%F %T')"
  "$PY_ML" msapi.py train --config "$NL_MODEL" --arch physics --physics-strict --residual-max-K 2 --tag physics_strict_resid2 \
      "${args[@]}" --threads "$THR" --workers 1 > "logs/train_$name.log" 2>&1 || { echo "!! training $name failed (logs/train_$name.log)"; return 1; }
}
ref_one() {     # ref_one <run>: MERRA-2 1981-2014 at sigma 2
  check_out "$DS/merra2_historical_mspr$MSPR/$1" "$1" 34 > /dev/null 2>&1 && { echo "    reference done: $1"; return 0; }
  "$PY_ML" 6_apply/apply_piml.py --config "$NL_MODEL" --model merra2 --scenario historical --arms "$1" --threads "$THR" \
      --map-sigma-pr $MSPR --out-suffix _mspr$MSPR > "logs/ref_$1.log" 2>&1 \
    && check_out "$DS/merra2_historical_mspr$MSPR/$1" "$1" 34 || { echo "!! reference $1 failed (logs/ref_$1.log)"; return 1; }
}
rain_one() {    # rain_one <v7i run>
  local r=$1 r1=${1/_v7i/_v7i_rd1r} r7=${1/_v7i/_v7i_rd7}
  "$PY_ML" 4_train/refit_raindist.py cache --run "$r" > "logs/refit_cache_$r.log" 2>&1 || { echo "!! refit cache $r"; return 1; }
  "$PY_ML" 4_train/refit_raindist.py fit --run "$r" --tag rd1r --occurrence-only --ww 1 --no-nll --wet-scale 0.925 --steps 2400 \
      > "logs/refit_fit_$r.log" 2>&1 || { echo "!! refit $r (logs/refit_fit_$r.log)"; return 1; }
  "$PY_ML" 4_train/fit_raintail_qdm.py --run "$r1" --tag rd7 --threads 2 > "logs/qdm_$r.log" 2>&1 || { echo "!! QDM factors $r"; return 1; }
  "$PY_ML" 4_train/fit_raintail_refq.py --run "$r7" > "logs/refq_$r.log" 2>&1 || { echo "!! reference quantiles $r"; return 1; }
  echo "    rain correction done: $r7"
}
export -f train_one ref_one rain_one sfx check_out; export PY_ML NL_MODEL MSAPE_RUNS DS MSPR THR
say "4a train ${#V7I[@]} runs, $PAR at a time";  printf '%s\n' $SEEDS | xargs -P "$PAR" -I{} bash -c 'train_one {}'
for r in "${V7I[@]}"; do [ -f "$MSAPE_RUNS/merra2_$r/final.weights.h5" ] || { echo "!! $r not trained"; exit 1; }; done
say "4b MERRA-2 references of the trained runs";   printf '%s\n' "${V7I[@]}" | xargs -P "$PAR" -I{} bash -c 'ref_one {}'
E=$MSAPE_RUNS/eval_merra2_2010-2014_v7i_mspr$MSPR
if [ -f "$E/metrics.json" ]; then echo "    4c done already"; else
  say "4c scores 2010-2014 at sigma $MSPR"
  "$PY_ML" 5_evaluate/evaluate_piml.py --config "$NL_MODEL" --years 2010 2011 2012 2013 2014 --arms "${V7I[@]}" \
      --no-bc --no-stations --map-sigma-pr $MSPR --tag-suffix _v7i_mspr$MSPR > logs/eval_2010-2014.log 2>&1 \
    || { echo "!! evaluation failed (logs/eval_2010-2014.log)"; exit 1; }
fi
say "4d rain correction";   printf '%s\n' "${V7I[@]}" | xargs -P "$PAR" -I{} bash -c 'rain_one {}'
say "4e MERRA-2 references of the corrected runs"; printf '%s\n' "${RD7[@]}" | xargs -P "$PAR" -I{} bash -c 'ref_one {}'
say "stage 4 done: ${RD7[*]}"
