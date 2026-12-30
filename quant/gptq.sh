#!/bin/bash
# Step 1 of the weights: 4-bit GPTQ of Qwen3.5-4B's 32 layers with ANEMLL Forge's qwen38_gptq_27b.py (sequential, layer
# by layer, on the GPU via MPS). Step 2: the LM head alone (quant/head_gptq.py). Step 3: layers 0-15 in 8-bit
# (quant/mixed_int8.py). scripts/build.sh runs all three.
#   quant/gptq.sh [tag] [ENV=value ...]        -> <Q4B_WORK>/gptq/export/<tag>/layer_NN[_mixer].safetensors
# MLP and mixers: one 16-entry LUT per matrix + a scale per output row. Attention k / v: INT8 per channel.
# AW=1 ASYM=1: each matrix targets the bf16 model's output, computed from the quantized model's input.
# Calibration: 16 WikiText + 16 Chinese Wikipedia + 32 chat rows (quant/calib_chat.py). Without the chat rows the chat
# agreement drops from 86% to 81% (docs/results.md).
set -euo pipefail
cd "$(dirname "$0")/.."; ROOT=$PWD
abs() { case $1 in /*) echo "$1";; *) echo "$ROOT/$1";; esac; }
SRC=$(abs "${Q4B_SRC:-models/Qwen3.5-4B}"); W=$(abs "${Q4B_WORK:-work}"); FORGE=$(abs "${FORGE_DIR:-third_party/anemll-forge}")
TAG=${1:-lut4_gptq_chat64}; [ $# -gt 0 ] && shift
cd "$FORGE/scripts"
env MODEL="$SRC" WIKI="$W/data" OUT="$W/gptq" TAG="$TAG" \
  FORMAT="LUT4 per-tensor + pcs" METHOD=gptq BASIS=plain MIXER="LUT4 per-tensor + pcs" KV_FMT="INT8 per-channel" \
  HEAD="" BASELINE=0 BATCH=2 AW=1 ASYM=1 NCAL=64 CAL_MIX="$W/data/zh_cal_rows.npy:16,$W/data/chat_cal_rows.npy:32" "$@" \
  "$ROOT/.venv-gptq/bin/python" -u qwen38_gptq_27b.py
