#!/bin/sh
# Run the next unfinished stage of the native RL/SFT comparison; inputs are the frozen train release and tool protocol.
# Usage: sh scripts/run_native_answer_rl.sh RUN assets|compare. Run from the task checkout inside tmux.
set -eu
run=$1
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export NO_PROXY=api.mixrouter.com no_proxy=api.mixrouter.com
py=/opt/conda/envs/spatialframe/bin/python
asset() {
    "$py" -c 'import sys; from pathlib import Path; sys.path.insert(0,"scripts"); import native_answer_rl as n; r=Path(sys.argv[1]).resolve(); n.routes(r) if sys.argv[2]=="routes" else n.tools_stage(r,sys.argv[2])' "$run" "$1"
}
case "$2" in
assets)
    if [ ! -f "$run/packet.jsonl" ]; then asset routes; fi
    asset candidates
    asset api
    ;;
compare)
    if [ ! -f "$run/bindings.json" ]; then "$py" scripts/train_native_answer_rl.py "$run" bind; fi
    if [ ! -f "$run/smoke/result.json" ]; then "$py" scripts/train_native_answer_rl.py "$run" smoke; fi
    "$py" scripts/train_native_answer_rl.py "$run" smoke_eval
    for seed in 20261120 20261121 20261122; do
        for arm in RL SFT; do
            if [ ! -f "$run/${arm}_${seed}/result.json" ]; then
                "$py" scripts/train_native_answer_rl.py "$run" train --arm "$arm" --seed "$seed"
            fi
            if [ ! -f "$run/${arm}_${seed}/score.json" ]; then
                "$py" scripts/train_native_answer_rl.py "$run" eval --arm "$arm" --seed "$seed"
            fi
        done
    done
    "$py" scripts/train_native_answer_rl.py "$run" report
    "$py" scripts/report_native_answer_rl.py "$run" "$run/delivery"
    ;;
*) exit 2 ;;
esac
