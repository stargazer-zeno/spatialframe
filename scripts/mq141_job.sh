#!/usr/bin/env bash
# Run MQ141 on one assigned GPU, from any directory. Usage and inputs are
# documented in reports/mq141_smoke. --check only validates CPU dependencies.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test "$#" -eq 7 || { test "$#" -eq 8 && test "$8" = --check; } || exit 64
base=$1
teacher=$2
models=$3
assets=$4
profile=$5
qpy=$6
ipy=$7
mode=${8:-live}
pin=$(cut -d' ' -f1 "$base/inputs.sha256")
sha256sum --quiet -c "$base"/{inputs,q4,q8,iv,launch}.sha256
unset PYTHONPATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if test "$mode" = --check;then
    export CUDA_VISIBLE_DEVICES=""
    (
        source "$profile" pose
        python -B - "$models" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,"scripts")
import mq141_tools,cv2,onnxruntime,rtmlib
from mq33_backends import versions,processor
from mq33_inputs import verify_models
from mq77_policy import require
root=Path(sys.argv[1])
v=versions()
print("sensors",v)
require(all(v[k]==s for k,s in dict(onnxruntime="1.23.2",rtmlib="0.0.16",
        torch="2.6.0+cu124",transformers="5.14.1").items()),"sensor environment")
verify_models(root)
processor(root)
PY
    )
    "$qpy" -B - "$models" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,"scripts")
import mq141_capture
from mq79_capture import DEPTH,FILES
from mq8_data import digest
from mq77_policy import require
from transformers import AutoImageProcessor
root=Path(sys.argv[1])/"Depth-Anything-V2-Small-hf"/"versions"/DEPTH
require(all(digest(root/k)==v for k,v in FILES.items()),"depth revision")
AutoImageProcessor.from_pretrained(root,local_files_only=True)
print("depth processor and weights verified")
PY
    "$ipy" -B - "$base/inputs" "$pin" "$assets" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,"scripts")
from mq141_capture import frozen
from mq141_review import read_checks
from mq141_requests import image
src=Path(sys.argv[1])
read_checks(src.parent,sys.argv[2])
print("sample",len([image(Path(sys.argv[3]),r).size for r in frozen(src,sys.argv[2])]))
PY
    echo "CPU checks only. No model forward."
    exit 0
fi
host=$(hostname -s)
test -z "${MQ141_VERIFIED_HOST:-}" || test "$host" = "$MQ141_VERIFIED_HOST"
out="artifacts/runs/$(date -u +%Y%m%dT%H%M%SZ)_${host}_mq141_gpu"
mkdir "$out"
echo "$out"
trap 'status=$?; echo "$status" > "$out/exit"' EXIT
exec >"$out/run.log" 2>&1
date -u
hostname
id -u
git rev-parse HEAD
sha256sum "$base"/{inputs,launch}.sha256
nvidia-smi --query-gpu=name,uuid,memory.free,utilization.gpu,driver_version --format=csv
# Enumerate via CUDA first to keep scheduler visibility and UUID binding.
uuid=$("$ipy" -B - <<'PY'
import torch,subprocess
def query(k):
    return subprocess.check_output(["nvidia-smi","--query-"+k,"--format=csv,noheader,nounits"],text=True).splitlines()
def norm(x):
    return str(x).lower().removeprefix("gpu-").replace("-","")
busy=set(query("compute-apps=gpu_uuid"))
allowed={norm(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())}
for line in query("gpu=uuid,memory.free,utilization.gpu"):
    u,m,x=map(str.strip,line.split(","))
    if norm(u) in allowed and u not in busy and int(m)>=40000 and int(x)<=5:
        print(u)
        break
else:
    raise SystemExit("No free assigned GPU with 40000 MiB available")
PY
)
[[ $uuid = GPU-* && $uuid != *$'\n'* ]]
export CUDA_VISIBLE_DEVICES="$uuid"
echo "$uuid" > "$out/device"
idle_gpu(){
    local active
    active=$(nvidia-smi --id="$uuid" --query-compute-apps=pid --format=csv,noheader)
    test -z "$active" || { echo "Device occupied, stop"; exit 67; }
}
export XDG_CACHE_HOME="$PWD/$out/cache" HF_HOME="$PWD/$out/cache/hf"
set -x
(
    set +x
    source "$profile" pose
    set -x
    export CUDA_VISIBLE_DEVICES="$uuid"
    idle_gpu
    python -B -u scripts/mq141_tools.py pose "$assets" "$models" "$base/inputs" "$pin" "$out"
)
idle_gpu
"$qpy" -B -u scripts/mq141_tools.py depth "$assets" "$models" "$base/inputs" "$pin" "$out"
for k in q4 q8 iv; do
    py="$qpy"
    if test "$k" = iv;then py="$ipy";fi
    idle_gpu
    "$py" -B -u scripts/mq141_capture.py "$k" "$assets" "$models" "$teacher" "$base/inputs" "$pin" "$out"
done
"$ipy" -B -u scripts/mq141_review.py live "$base/inputs" "$pin" "$out/review" "$assets" "$base" "$out"
date -u
