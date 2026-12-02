#!/usr/bin/env bash
# BW-FISTA vs FB-GVI for Gaussian variational inference (see README.md).
#
#   vi_bench/run.sh run --problem quadratic --oracle stoch [--batch 1 10 100] [--preset quick] ...
#   vi_bench/run.sh run --problem logistic  --oracle det   [--horizons 10 100 1000] ...
#   vi_bench/run.sh report results/<run directory>              # rebuild report.md + figures
#   vi_bench/run.sh info --problem logistic [--batch 1 10]      # constants and theory steps
#   vi_bench/run.sh paper results/<run> [...] [--out DIR]       # the paper's panels
#   vi_bench/run.sh test [pytest args]                          # the test suite
#
# `python -m vi_bench run --help` lists every option.  Set PYTHON=... to choose the interpreter.
# Every command runs from the repository root: relative paths are relative to it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$HERE")"                      # the folder above vi_bench/, so `-m vi_bench` resolves

#  the arrays are tiny (d ~ 10): BLAS threads only fight the worker processes of --jobs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1

PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  if command -v python >/dev/null 2>&1; then PY=python; else PY=python3; fi
fi

cmd="${1:-help}"
[[ $# -gt 0 ]] && shift

case "$cmd" in
  run|report|info|paper)
    exec "$PY" -m vi_bench "$cmd" "$@"
    ;;
  test)
    exec "$PY" -m pytest -q "$@"                     # settings in pytest.ini
    ;;
  help|-h|--help)
    sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    ;;
  *)
    echo "unknown command '$cmd' (run | report | info | paper | test | help)" >&2
    exit 2
    ;;
esac
