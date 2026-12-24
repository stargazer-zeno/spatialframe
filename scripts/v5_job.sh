#!/usr/bin/env bash
# V5 PPU: stage verified synthetic data, extract on independent devices, fit or predict.
# Usage: bash scripts/v5_job.sh train | eval ABS_FIT | pilot | smoke[-train | -eval ABS_FIT]
# Deploy the sources with sources.sha256 and inputs.tar alongside the code directory.
set -euo pipefail
umask 077
code=$(cd "$(dirname "$0")/.." && pwd -P)
base=$(dirname "$code")
cd "$code"
mode=${1:?expected train, eval, pilot or smoke}
small=0
case "$mode" in
    smoke-train) small=1; mode=train ;;
    smoke-eval) small=1; mode=eval ;;
    smoke) small=1 ;;
esac
fit=${2:-}
case "$mode" in
    train) split=train; train=1200; dev=0 ;;
    eval) split=dev; train=0; dev=200; [[ "$fit" = /* && -s "$fit/summary.json" ]] ;;
    pilot) split=both; train=128; dev=48 ;;
    smoke) split=both; train=4; dev=4 ;;
    *) exit 2 ;;
esac
if [[ "$mode" != eval && -n "$fit" ]]; then exit 2; fi
if ((small)); then
    if ((train)); then train=4; fi
    if ((dev)); then dev=4; fi
fi
envdir=${SF_V5_ENV:-$HOME/miniforge3/envs/spatialframe-ppu-v1}
py="$envdir/bin/python"
model=${SPATIALFRAME_MODEL_DIR:-$base/../../models/Qwen3.5-4B}
root=${SF_V5_WORK:-$base/runs}
data=${SF_V5_ARCHIVE:-$base/inputs.tar}
[[ -x "$py" && -s "$model/model.safetensors.index.json" && -s "$data" ]]
[[ -z "${SF_V5_HOST:-}" || "$SF_V5_HOST" == "$(hostname)" ]]
sha256sum --quiet --check sources.sha256
echo "$(cat inputs.sha256)  $data" | sha256sum --quiet --check
run="$root/$(date -u +%Y%m%dT%H%M%SZ)_$(hostname)_${1}_$$"
mkdir -p "$root"
mkdir "$run"
echo "SpatialFrame run $run"
trap 'status=$?; echo "$status" > "$run/exit"; date -u; echo "status=$status $run"' EXIT
exec > >(tee "$run/main.log") 2>&1
date -u; hostname; id
printf '%q ' bash "$0" "$@" > "$run/command.txt"
printf '\n' >> "$run/command.txt"
cp sources.sha256 inputs.sha256 "$run/"
export PATH="$envdir/bin:$PATH" CONDA_PREFIX="$envdir"
export HF_HOME="$run/hf" XDG_CACHE_HOME="$run/cache" PYTORCH_KERNEL_CACHE_PATH="$run/kernel-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir "$HF_HOME" "$XDG_CACHE_HOME" "$PYTORCH_KERNEL_CACHE_PATH"
unset PYTHONPATH
ppu-smi | tee "$run/ppu.txt"
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
count=${#cards[@]}
[[ $count -ge 1 && $count -le 4 ]]
[[ $(printf '%s\n' "${cards[@]}" | sort -u | wc -l) -eq $count ]]
for card in "${cards[@]}"; do [[ "$card" =~ ^[0-9]+$ ]]; done
"$py" -B -I -c 'import torch,sys,transformers,importlib.metadata as m; print(sys.executable,sys.version,torch.__version__,transformers.__version__,torch.cuda.device_count()); print("\n".join(sorted(str(p.name)+"=="+p.version for p in m.distributions())))' > "$run/environment.txt"
head -1 "$run/environment.txt"
# The immutable source archive is on durable storage. Only the extracted copy is temporary.
stage=$(mktemp -d "${TMPDIR:-/tmp}/spatialframe-input.XXXXXXXXXX")
trap 'status=$?; echo "$status" > "$run/exit"; date -u; echo "status=$status $run"; "$py" -I -B -c "import shutil,sys;shutil.rmtree(sys.argv[1],ignore_errors=True)" "$stage"' EXIT
if [[ "$mode" == eval ]]; then
    tar -xf "$data" -C "$stage" public/dev.jsonl images
else
    tar -xf "$data" -C "$stage"
    (cd "$stage"; sha256sum --quiet -c bundle.sha256)
fi
echo "mode=$mode workers=$count train=$train dev=$dev model=$model"
pids=()
for ((i=0; i<count; i++)); do
    CUDA_VISIBLE_DEVICES="${cards[$i]}" "$py" -B -I -u scripts/v5_features.py \
        --model "$model" --data "$stage" --out "$run/cache-vlm" --split "$split" \
        --train "$train" --dev "$dev" --batch 2 --rank "$i" --workers "$count" \
        > "$run/worker-$i.log" 2>&1 &
    pids+=("$!")
    echo "worker=$i pid=$! card=${cards[$i]}"
done
fail=0
for ((i=0; i<count; i++)); do
    if wait "${pids[$i]}"; then echo 0 > "$run/worker-$i.exit"; else
        echo "$?" > "$run/worker-$i.exit"; fail=1
    fi
    tail -c 700 "$run/worker-$i.log"
done
[[ $fail = 0 ]]
"$py" -B -I - "$run/cache-vlm" "$stage" "$train" "$dev" "$count" <<'PY'
import json,sys,hashlib
from pathlib import Path
cache,data=map(Path,sys.argv[1:3])
for split, size in zip(('train','dev'),map(int,sys.argv[3:5])):
    if not size: continue
    ids=[json.loads(line)['id'] for line in (data/'public'/f'{split}.jsonl').read_text().splitlines()][:size]
    got=[]
    for rank in range(int(sys.argv[5])):
        path=cache/split/f'part-{rank:03d}.json'
        meta=json.loads(path.read_text())
        if hashlib.sha256(path.with_suffix('.pt').read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError('corrupt feature cache')
        got.extend(meta['ids'])
    if got!=ids or len(got)!=size: raise ValueError('shards do not cover full protocol')
    print(split,len(got),'scenes',8*len(got),'questions')
PY
export CUDA_VISIBLE_DEVICES="${cards[0]}"
if ((train)); then
    fit="$run/fit"
    epochs=20
    if ((small)); then epochs=1; fi
    "$py" -B -I -u scripts/v5_probe.py train --features "$run/cache-vlm/train" --gold "$stage/train.jsonl" \
        --device cuda:0 --out "$fit" --epochs "$epochs" --seed 20261224
    echo "Training summary $fit/summary.json"
    if [[ $mode = train ]]; then
        next=eval
        if ((small)); then next=smoke-eval; fi
        printf 'Evaluation command: bash %q %q %q\n' "$code/scripts/v5_job.sh" "$next" "$fit"
    fi
fi
if ((dev)); then
    "$py" -B -I -u scripts/v5_probe.py eval --features "$run/cache-vlm/dev" --fit "$fit" \
        --device cuda:0 --out "$run/pred"
    echo "Blind predictions $run/pred/summary.json"
fi
