#!/usr/bin/env bash
# Run the SymPL observer on a gpuq worker. Inputs: S3A_RUN WEIGHTS OVERLAY NEW_OUT.
# Use S3b libraries and the verified NAS archive. Save traces and PNGs in NEW_OUT.
set -euo pipefail
: "${GPUQ_JOB_ID:?requires gpuq}"
src=$1
weights=$2
archive=$3
dest=$4
printf '%s  %s\n' 1e29b75abf0f75f13a23fb716e4d1c07435e1404ff5712020d1de1c8a1412070 "$archive" | sha256sum --check
scratch=$(mktemp -d)
trap 'python -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
tar -xf "$archive" -C "$scratch"
export PYTHONPATH="$PWD/src:$PWD/scripts:$scratch/sf4s3b/deps:$scratch/sf4s3/deps"
export LD_LIBRARY_PATH="$scratch/sf4s3/gl/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
python -Bu scripts/v4_s3e_record.py "$src" "$weights" "$dest"
