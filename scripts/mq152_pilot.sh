#!/usr/bin/env bash
# MQ152 single-card guard. Usage: bash scripts/mq152_pilot.sh INPUTS PIN NEW [--resume].
# Inputs: frozen study, assigned host, device UUID, time budget. Output: local pilot directory.
set -euo pipefail
umask 077
test "$(hostname -s)" = "${MQ152_HOST:?check the current node first}"
test "$#" = 3 || { test "$#" = 4 && test "$4" = --resume; }
case "${MQ152_DEVICE:?assign a free GPU UUID}" in GPU-*) ;; *) exit 2 ;; esac
test "${MQ152_SECONDS:?remaining pilot seconds}" -le 1200
test "$MQ152_SECONDS" -gt 0
test -x "${MQ152_PYTHON:?supply the checked Python path}"
gpu="$MQ152_DEVICE"
line=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
echo "$line"
IFS=, read -r uuid free busy <<<"$line"
test "$uuid" = "$gpu"
test "$free" -ge 4096
test "$busy" -eq 0
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
unset PYTHONPATH
exec timeout --kill-after=20 "$MQ152_SECONDS" "$MQ152_PYTHON" -B -u scripts/mq152_gpu.py "$@"
