#!/usr/bin/env bash
# MirrorQA inference only. See reports/mq146_job for the seven paths and
# --check, --smoke and default modes. Each live call writes a fresh run.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test "$#" = 7 || test "$#" = 8 || exit 64
base=$1
teacher=$2
models=$3
assets=$4
profile=$5
qpy=$6
ipy=$7
case "${8:-full}" in
    --check) mode=check ;;
    --smoke) mode=smoke ;;
    full) mode=full ;;
    *) exit 64 ;;
esac
sha256sum --quiet -c "$base"/{inputs,bundle}.sha256
unset PYTHONPATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runner=scripts/mq146_run.py
test -x "$qpy" && test -x "$ipy" || exit 65
if test "$mode" = check;then
    export CUDA_VISIBLE_DEVICES=""
    for panel in full smoke;do
        "$ipy" -B "$runner" verify "$panel" "$base" "$assets" "$models" "$teacher" "$base"
    done
    paths=(smoke "$base" "$assets" "$models" "$teacher" "$base")
    (
        source "$profile" pose
        python -B "$runner" check-pose "${paths[@]}"
    )
    "$qpy" -B "$runner" check-qwen "${paths[@]}"
    "$ipy" -B "$runner" check-iv "${paths[@]}"
    echo "Both input panels and all model environments checked without inference"
    exit 0
fi
host=$(hostname -s)
if [[ -n "${MQ146_VERIFIED_HOST:-}" ]];then test "$host" = "$MQ146_VERIFIED_HOST";fi
# Keep this lock across all children of a live job. Old results stay immutable.
exec 9<"$base/job.sh"
flock -n 9 || { echo "Another launch is active" >&2; exit 73; }
runs=artifacts/runs
for old in "$runs"/*_mq146_"${mode}"_gpu;do
    if test -d "$old" && { test ! -s "$old/exit" || test "$(cat "$old/exit")" = 0 || test -e "$old/review/seal.json"; };then
        echo "Review prior run before proceeding: $old" >&2
        exit 74
    fi
done
out="$runs/$(date -u +%Y%m%dT%H%M%SZ)_${host}_mq146_${mode}_gpu"
mkdir "$out"
echo "$out"
trap 'rc=$?; echo "$rc" > "$out/exit"' EXIT
exec > >(tee "$out/run.log") 2>&1
date -u;hostname;id -u
git rev-parse HEAD | tee "$out/head"
sha256sum "$base"/{inputs,bundle}.sha256 | tee "$out/source.sha256"
nvidia-smi --query-gpu=name,uuid,memory.free,utilization.gpu,driver_version --format=csv
uuid=$("$ipy" -B - <<'PY'
import subprocess,torch
def q(k):
    return subprocess.check_output(["nvidia-smi","--query-"+k,"--format=csv,noheader,nounits"],text=True).splitlines()
norm=lambda x:str(x).lower().removeprefix("gpu-").replace("-","")
permitted={norm(torch.cuda.get_device_properties(j).uuid) for j in range(torch.cuda.device_count())}
busy=set(q("compute-apps=gpu_uuid"))
for line in q("gpu=uuid,name,memory.total,memory.free,utilization.gpu"):
    u,name,total,free,util=map(str.strip,line.split(","))
    if norm(u) in permitted and u not in busy and "A100" in name and int(total)>=79000 and int(free)>=40000 and int(util)<=5:
        print(u)
        break
else:
    raise SystemExit("No idle allocated A100 80GB")
PY
)
[[ "$uuid" == GPU-* && "$uuid" != *$'\n'* ]]
echo "$uuid" > "$out/device"
export CUDA_VISIBLE_DEVICES="$uuid"
isolated_cache(){
    export XDG_CACHE_HOME="$PWD/$out/cache" HF_HOME="$PWD/$out/cache/hf"
    export TORCH_HOME="$PWD/$out/cache/torch" MPLCONFIGDIR="$PWD/$out/cache/mpl"
}
idle_gpu(){
    local active
    active=$(nvidia-smi --id="$uuid" --query-compute-apps=pid --format=csv,noheader)
    test -z "$active" || { echo "Selected device occupied" >&2; exit 67; }
}
isolated_cache
paths=("$mode" "$base" "$assets" "$models" "$teacher" "$out")
(
    source "$profile" pose
    export CUDA_VISIBLE_DEVICES="$uuid"
    isolated_cache
    idle_gpu
    python -B -u "$runner" pose "${paths[@]}"
)
for phase in depth q4 q8 iv;do
    date -u
    py=$qpy
    if test "$phase" = iv;then py=$ipy;fi
    idle_gpu
    "$py" -B -u "$runner" "$phase" "${paths[@]}"
done
sha256sum --quiet -c "$out/source.sha256" "$base"/{inputs,bundle}.sha256
CUDA_VISIBLE_DEVICES="" "$ipy" -B -u scripts/mq146_review.py "$mode" "$base" "$assets" "$out" "$out/review"
sha256sum "$out"/{pose,observed,q4,q8,iv,review}/seal.json > "$out/results.sha256"
sha256sum --quiet -c "$out/results.sha256"
date -u
