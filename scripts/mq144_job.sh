#!/usr/bin/env bash
# Numerical MQ144 check on one assigned GPU. See reports/mq144_precision.
# Arguments: RUN_ROOT MQ141 FIRST_GPU MQ144 ASSETS MODEL_DIR PYTHON [--check].
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test "$#" = 7 || { test "$#" = 8 && test "$8" = --check; } || exit 64
RUNS=$1
Y141=$2
G=$3
L=$4
ASSETS=$5
MODEL=$6
V=$7
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
export TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
sha256sum --quiet -c "$L"/{inputs,inputcode,plan,probe,readcode,launcher}.sha256
if test "${8:-}" = --check; then
    export CUDA_VISIBLE_DEVICES=""
    "$V" -B - "$Y141" "$G" "$L/inputs" "$ASSETS" "$MODEL" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,"scripts")
import torch,transformers
from mq91_backend import verify
from mq144_probe import INPUTS,capture,req,seal,load
from mq77_policy import require
base,run,src,assets,model=map(Path,sys.argv[1:])
require(torch.__version__=="2.6.0+cu124" and transformers.__version__=="4.57.3","environment")
verify(model)
seal(src,INPUTS)
rows,raw=capture(base,run)
count=0
for r,z,t in zip(rows,raw,load(src/"rows.json"),strict=True):
    pics=req.materialize(assets,r,z["jobs"])
    require(list(pics)==t["views"] and z["uid"]==r["uid"]==t["uid"],"input")
    count+=len(z["packets"])
require(count==70,"capture")
print("CPU checks passed",len(rows),count)
PY
    exit 0
fi
test -z "${MQ144_VERIFIED_HOST:-}" || test "$(hostname -s)" = "$MQ144_VERIFIED_HOST"
test -w "$RUNS"
out="$RUNS/$(date -u +%Y%m%dT%H%M%SZ)_$(hostname -s)_mq144_gpu"
mkdir "$out"
echo "$out"
trap 's=$?;echo "$s" > "$out/exit"' EXIT
exec > >(tee "$out/run.log") 2>&1
date -u;hostname;id -u;git rev-parse HEAD
export XDG_CACHE_HOME="$PWD/$out/cache" HF_HOME="$PWD/$out/cache/hf"
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
uuid=$("$V" -B - <<'PY'
import subprocess,torch
def read(k):
    return subprocess.check_output(["nvidia-smi","--query-"+k,"--format=csv,noheader,nounits"],text=True).splitlines()
norm=lambda x:str(x).lower().removeprefix("gpu-").replace("-","")
busy=set(read("compute-apps=gpu_uuid"))
allowed={norm(torch.cuda.get_device_properties(j).uuid) for j in range(torch.cuda.device_count())}
for line in read("gpu=uuid,memory.free,utilization.gpu"):
    uid,free,util=map(str.strip,line.split(","))
    if uid not in busy and norm(uid) in allowed and int(free)>=40000 and int(util)<=5:
        print(uid)
        break
else:
    raise SystemExit("No idle assigned GPU")
PY
)
[[ "$uuid" == GPU-* ]]
export CUDA_VISIBLE_DEVICES="$uuid"
echo "$uuid" > "$out/device"
active=$(nvidia-smi --id="$uuid" --query-compute-apps=pid --format=csv,noheader)
test -z "$active"
"$V" -B -u scripts/mq144_probe.py "$Y141" "$G" "$L/inputs" "$ASSETS" "$MODEL" "$out/capture"
pin=$(sha256sum "$out/capture/seal.json" | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES="" "$V" -B scripts/mq144_readout.py "$Y141" "$G" "$L/inputs" "$out/analysis" --probe "$out/capture" "$pin"
realpath "$out/analysis/precision.json"
cat "$out/analysis/precision.json"
date -u
