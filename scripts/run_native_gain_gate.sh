#!/usr/bin/env bash
# Run or resume the frozen native-answer gain study. Pass a task-specific NAS run directory.
# Each phase consumes its predecessor's bound records and leaves receipts or a failure status.
set -euo pipefail
run_dir=${1:?missing run directory}
py=${SPATIALFRAME_PYTHON:-python}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$(dirname "$run_dir")"
exec 9>"$run_dir.controller.lock"
flock -n 9
phase=start
status() {
    local temporary="$run_dir.status.tmp"
    printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$1" "$phase" > "$temporary"
    mv "$temporary" "$run_dir.status"
}
trap 'ret=$?; if (( ret != 0 )); then status failed; fi' EXIT
step() {
    phase="$1"
    shift
    status running
    "$py" "$@"
}
step prepare scripts/score_native_gain_gate.py "$run_dir" prepare
step pilot scripts/eval_native_gain_gate.py "$run_dir" pilot
step smoke scripts/score_native_gain_gate.py "$run_dir" smoke
step train_scores scripts/score_native_gain_gate.py "$run_dir" train
step fit scripts/eval_native_gain_gate.py "$run_dir" fit
step dev_scores scripts/score_native_gain_gate.py "$run_dir" dev
step verify scripts/score_native_gain_gate.py "$run_dir" verify
step dev scripts/eval_native_gain_gate.py "$run_dir" dev
step report scripts/eval_native_gain_gate.py "$run_dir" report
phase=unittest
status running
"$py" -m unittest discover -s tests -v > "$run_dir/final_unittest.log" 2>&1
status complete
