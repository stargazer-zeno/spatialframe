#!/usr/bin/env bash
# MQ153 single-card guard. Usage: bash scripts/mq153_probe.sh INPUTS PIN MODELS NEW.
# Inputs: frozen study, assigned host, device UUID, time budget. Output: local sealed raw detections.
set -euo pipefail
umask 077
test "$(hostname -s)" = "${MQ153_HOST:?check the current node first}"
test "$#" = 4
case "${MQ153_DEVICE:?assign a free GPU UUID}" in GPU-*) ;; *) exit 2 ;; esac
test "${MQ153_SECONDS:?remaining pilot seconds}" -le 600
test "$MQ153_SECONDS" -gt 0
test -x "${MQ153_PYTHON:?supply the checked Python path}"
gpu="$MQ153_DEVICE"
line=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
echo "$line"
IFS=, read -r uuid free busy <<<"$line"
test "$uuid" = "$gpu"
test "$free" -ge 40000
test "$busy" -eq 0
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
exec timeout --kill-after=20 "$MQ153_SECONDS" "$MQ153_PYTHON" -B -u scripts/mq153_detect.py "$@"
