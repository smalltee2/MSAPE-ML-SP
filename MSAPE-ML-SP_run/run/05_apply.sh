#!/usr/bin/env bash
# Stage 5: downscale each GCM with the corrected runs, then validate and analyse (paper Sections 2.3.3-2.3.5):
#   5a  input check against the training distribution (stops at |z| > 3)
#   5b  apply (with the stochastic rain) and mean-adjust each run, historical first (the SSPs reuse its shift)
#   5c  quantile adjustment of the stochastic rain (fitted on 1981-2009) and the corrected rain stores
#   5d  validation of 1981-2014 against AgERA5 and CHIRPS, unadjusted and mean-adjusted
#   5e  projected change against 1995-2014
# Usage: bash run/05_apply.sh [gcm ...]   (default: every GCM in config/msape.env). Resumable.
. "$(dirname "$0")/common.sh"
MODELS=${*:-$(gcm_dirs)}
case " $SCENARIOS " in *" ssp245 "*) STORE=proj;; *) STORE=proj585;; esac   # rain-store windows (6_apply/rd4_qdm_store.py)
for r in "${RD7[@]}"; do
  [ -f "$MSAPE_RUNS/merra2_$r/raintail_refq.npz" ] || { echo "!! $r: run stage 4 first"; exit 1; }
  check_out "$DS/merra2_historical_mspr$MSPR/$r" "$r" 34 > /dev/null || { echo "!! MERRA-2 reference of $r not complete"; exit 1; }
done
apply_one() {   # apply_one <gcm> <run>
  local m=$1 r=$2 sc A lg=logs/apply_${1}_$2.log
  for sc in historical $SCENARIOS; do
    A=$DS/${m}_${sc}_anchored_smooth/$r
    check_out "$A" "$r" "$(nyears $sc)" > /dev/null 2>&1 && { echo "    $m $r $sc: done"; continue; }
    "$PY_ML" 6_apply/apply_piml.py --config "$NL_MODEL" --model "$m" --scenario "$sc" --arms "$r" --stochastic \
        --threads "$THR" --map-sigma-pr $MSPR >> "$lg" 2>&1 || { echo "!! $m $r $sc apply ($lg)"; return 1; }
    "$PY_ML" 6_apply/anchor_blocks.py --config "$NL_MODEL" --model "$m" --scenario "$sc" --arms "$r" \
        --smooth --smooth-sigma 3 --ref-suffix _mspr$MSPR >> "$lg" 2>&1 || { echo "!! $m $r $sc mean adjustment ($lg)"; return 1; }
    check_out "$A" "$r" "$(nyears $sc)" >> "$lg" 2>&1 || { echo "!! $m $r $sc output incomplete ($lg)"; return 1; }
    echo "    $m $r $sc: applied and mean-adjusted  $(date '+%F %T')"
  done
}
export -f apply_one check_out nyears; export PY_ML NL_MODEL MSAPE_RUNS DS MSPR THR SCENARIOS
for m in $MODELS; do
  L=logs/$m; V=$DS/validate_${m}_historical_anchored_smooth_1981-2014_rd8
  say "$m 5a input check"
  for sc in historical $SCENARIOS; do
    "$PY_ML" 6_apply/apply_piml.py --config "$NL_MODEL" --model "$m" --scenario "$sc" --arms "${RD7[0]}" --check > "${L}_check_$sc.log" 2>&1 \
      || { echo "!! $m $sc: inputs differ from the training distribution (${L}_check_$sc.log)"; exit 1; }
  done
  say "$m 5b apply and mean adjustment, ${#RD7[@]} runs, $PAR at a time"
  printf "$m %s\n" "${RD7[@]}" | xargs -P "$PAR" -L 1 bash -c 'apply_one "$0" "$1"'
  for r in "${RD7[@]}"; do for sc in historical $SCENARIOS; do
    check_out "$DS/${m}_${sc}_anchored_smooth/$r" "$r" "$(nyears $sc)" > /dev/null || { echo "!! $m $r $sc incomplete"; exit 1; }
  done; done
  "$PY_ML" 6_apply/verify_readable.py $(for sc in historical $SCENARIOS; do for r in "${RD7[@]}"; do echo "$DS/${m}_${sc}_anchored_smooth/$r"; done; done) \
      > "${L}_readable.log" 2>&1 || { echo "!! $m: unreadable files (${L}_readable.log)"; exit 1; }
  say "$m 5c quantile adjustment and corrected rain stores"
  OMP_NUM_THREADS=1 "$PY_ML" 6_apply/fit_quantile_anchor.py --config "$NL_MODEL" --model "$m" --workers "$PAR" --runs "${RD7[@]}" > "${L}_qanchor.log" 2>&1 \
    || { echo "!! $m quantile adjustment (${L}_qanchor.log)"; exit 1; }
  for st in val $STORE; do
    OMP_NUM_THREADS=1 "$PY_ML" 6_apply/rd4_qdm_store.py --config "$NL_MODEL" --model "$m" --store $st --qanchor --workers "$PAR" \
        --runs "${RD7[@]}" > "${L}_store_$st.log" 2>&1 || { echo "!! $m rain store $st (${L}_store_$st.log)"; exit 1; }
  done
  say "$m 5d validation 1981-2014"
  OMP_NUM_THREADS=1 "$PY_ML" 6_apply/validate_gcm.py --config "$NL_MODEL" --model "$m" --arms "${RD7[@]}" --tag-suffix _rd8 \
      > "${L}_validate_raw.log" 2>&1 || { echo "!! $m validation, unadjusted (${L}_validate_raw.log)"; exit 1; }
  [ -f "$V/metrics.json" ] || OMP_NUM_THREADS=1 "$PY_ML" 6_apply/validate_gcm.py --config "$NL_MODEL" --model "$m" --variant anchored_smooth \
      --arms "${RD7[@]}" --qdm-store val_qa --tag-suffix _rd8 > "${L}_validate.log" 2>&1 || { echo "!! $m validation (${L}_validate.log)"; exit 1; }
  say "$m 5e projected change"
  for sc in $SCENARIOS; do
    if [ $STORE = proj585 ]; then W="2021-2040 2041-2060 2081-2100"; T=rd8; else
      W=$([ $sc = ssp585 ] && echo "2041-2060 2081-2100" || echo "2081-2100"); T=rd8_$sc; fi
    [ -f "$DS/projections_${m}_anchored_smooth_$T/summary.csv" ] && { echo "    $sc done"; continue; }
    OMP_NUM_THREADS=1 "$PY_ML" 6_apply/analyze_projections.py --config "$NL_MODEL" --model "$m" --scenarios $sc --base 1995 2014 \
        --windows $W --skip-input-distance --tag $T --workers "$PAR" --variant anchored_smooth --arms "${RD7[@]}" \
        --qdm-store ${STORE}_qa > "${L}_projections_$sc.log" 2>&1 || { echo "!! $m $sc projections (${L}_projections_$sc.log)"; exit 1; }
  done
  say "$m done: $V, $DS/projections_${m}_anchored_smooth_*"
done
