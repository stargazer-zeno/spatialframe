#!/usr/bin/env bash
# Launch in a frozen gpuq workspace. Inputs: MODE S3A_RUN MODEL_ROOT TAR SHA OUT.
# For direct, ROOT denotes specialist weights. Append ARCHIVE PLAN_DIR DATASET [--native].
# Unpack isolated libraries on worker scratch and write only new NAS outputs.
set -euo pipefail
: "${GPUQ_JOB_ID:?requires gpuq}"
mode=$1
scope=$2
root=$3
tarball=$4
digest=$5
dest=$6
envdir=$(mktemp -d)
trap 'rm -rf -- "$envdir"' EXIT
printf '%s  %s\n' "$digest" "$tarball" | sha256sum --check
tar -xf "$tarball" -C "$envdir"
export PYTHONPATH="$PWD/src:$PWD/scripts:$envdir/sf4s3/deps"
export LD_LIBRARY_PATH="$envdir/sf4s3/gl/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
if [[ $mode == sympl ]]; then
    export PYTHONPATH="$PWD/src:$PWD/scripts:$envdir/sf4s3b/deps:$envdir/sf4s3/deps"
    python -B -u scripts/v4_s3b_run.py benchmark "$root" "$dest" --scope "$scope"
elif [[ $mode == direct ]]; then
    export PYTHONPATH="$envdir/transformers-d4a6b4099bc163a44335aca2dd25355fc16fa248/src:$PWD/src:$PWD/scripts:$envdir/sf4s3b/deps:$envdir/sf4s3/deps"
    python -B -u scripts/v4_s3d_direct.py "$root" "$7" "$dest" benchmark "$scope" "$8" "${@:9}"
elif [[ $mode == visual ]]; then
    python -B -u scripts/v4_s3_visual.py infer "$scope" "$root" "$dest"
else
    exit 2
fi
