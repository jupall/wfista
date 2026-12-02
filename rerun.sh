#!/usr/bin/env bash
# Rerun the paper's experiment: BW-FISTA vs FB-GVI for Gaussian VI on
#   (a) a quadratic potential: Gaussian target, kappa = 1e4, L = 1, and
#   (b) Bayesian logistic regression with a flat prior: Diao et al.'s data with the last feature
#       drawn with standard deviation 0.0281 (kappa_loc = 1e4, L = 1/4),
# each with the exact oracle (det) and the Monte Carlo oracle (stoch, m = 1, 10, 100, 1000),
# then the paper's panels.  See README.md.
#
#   ./rerun.sh                         # every step whose run is not finished yet, then the panels
#   ./rerun.sh logistic_stoch paper    # some steps only: quadratic_det quadratic_stoch
#                                      #   logistic_det logistic_stoch paper
#   JOBS=12 ./rerun.sh                 # worker processes (default: all cores but one)
#   REDO=1 ./rerun.sh quadratic_det    # recompute a finished run (ignores its cache)
#   PRESET=smoke OUT=/tmp/check ./rerun.sh   # a ~20 s end-to-end check of this script
#
# A finished run (OUT/RUN/summary.csv exists) is kept unless REDO=1.  An interrupted run
# resumes where it stopped (RUN/cache/).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PRESET="${PRESET:-full}"
OUT="${OUT:-results}"
if [[ -z "${JOBS:-}" ]]; then
  n="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)"
  JOBS=$(( n > 1 ? n - 1 : 1 ))
fi
RUNS=(quadratic_det_full quadratic_stoch_full logistic_det_full logistic_stoch_full)

run() {   # run DIR ARGS...: one run into OUT/DIR, unless it is finished
  local dir="$OUT/$1"
  shift
  if [[ -z "${REDO:-}" && -f "$dir/summary.csv" ]]; then
    echo "    $dir is finished: kept (REDO=1 recomputes it)"
    return
  fi
  bash vi_bench/run.sh run --preset "$PRESET" --jobs "$JOBS" --split ${REDO:+--force} "$@" \
    --out "$dir"
}

quadratic_det()   { run quadratic_det_full   --problem quadratic --oracle det; }
quadratic_stoch() { run quadratic_stoch_full --problem quadratic --oracle stoch; }
logistic_det()    { run logistic_det_full    --problem logistic --feature-scale 0.0281 --oracle det; }
logistic_stoch()  { run logistic_stoch_full  --problem logistic --feature-scale 0.0281 --oracle stoch; }
paper() {         # the panels of every finished run
  local have=() r
  for r in "${RUNS[@]}"; do
    if [[ -f "$OUT/$r/summary.csv" ]]; then have+=("$OUT/$r"); else echo "    no $OUT/$r yet: skipped"; fi
  done
  if [[ ${#have[@]} -eq 0 ]]; then echo "    no finished run in $OUT" >&2; return 1; fi
  bash vi_bench/run.sh paper "${have[@]}" --out "$OUT/paper_figures"
}

steps=("$@")
[[ ${#steps[@]} -eq 0 ]] && steps=(quadratic_det quadratic_stoch logistic_det logistic_stoch paper)
for s in "${steps[@]}"; do
  case "$s" in
    quadratic_det|quadratic_stoch|logistic_det|logistic_stoch|paper)
      echo "=== $s (preset $PRESET, $JOBS jobs) -> $OUT"
      "$s"
      ;;
    *)
      echo "unknown step '$s' (quadratic_det quadratic_stoch logistic_det logistic_stoch paper)" >&2
      exit 2
      ;;
  esac
done
