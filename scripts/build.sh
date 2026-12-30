#!/bin/bash
# The whole chain: calibration data -> 4-bit GPTQ (layers, then head) -> layers 0-15 in 8-bit -> Core AI programs with
# tree entries -> MTP drafter program -> first ANE compile -> checks.
#   scripts/build.sh [out dir]      (default models/Qwen3.5-4B-ANE-build)
#   needs scripts/setup.sh --gptq --gpu and scripts/download.sh --src
#   env Q4B_SRC (source checkpoint, default models/Qwen3.5-4B), Q4B_WORK (scratch, default ./work).
# Finished steps are skipped on a rerun. Not run end to end from an empty folder; the steps are the ones the released
# weights were made with (on a Mac mini M6 32 GB and a MacBook Pro M3 Pro 36 GB).
set -euo pipefail
cd "$(dirname "$0")/.."
export Q4B_SRC=${Q4B_SRC:-models/Qwen3.5-4B}
P=.venv/bin/python; X=.venv-mlx/bin/python; Q=.venv-gptq/bin/python; G=scripts/memguard.sh
W=${Q4B_WORK:-work}; OUT=${1:-models/Qwen3.5-4B-ANE-build}; E=$W/gptq/export
TAG=lut4_gptq_chat64; MIX=lut4_gptq_chat64_i8x16
mkdir -p "$W" logs "$OUT"

echo "== 1. calibration rows: WikiText-2 + Chinese Wikipedia, and bf16 chat answers (MLX)"
$P quant/calib_data.py "$W/data"
[ -f "$W/data/chat_cal_rows.npy" ] || $G logs/calib_chat $X quant/calib_chat.py "$Q4B_SRC" "$W/data/chat_cal_rows.npy"

echo "== 2. 4-bit GPTQ of the 32 layers"
[ -f "$E/$TAG/layer_31.safetensors" ] || $G logs/gptq quant/gptq.sh $TAG

echo "== 3. 4-bit GPTQ of the LM head alone (features on MLX, GPTQ on the CPU)"
if [ ! -f "$E/$TAG/lm_head.safetensors" ]; then
  NW=16 NZ=16 NC=32 $G logs/headfeat $X quant/head_gptq.py feats "$Q4B_SRC" "$E/$TAG" "$W/headfeats"
  NW=16 NZ=16 NC=32 $G logs/headgptq $Q quant/head_gptq.py gptq "$Q4B_SRC" "$W/headfeats" "$E/$TAG/lm_head.safetensors"
fi

echo "== 4. layers 0-15 in 8-bit instead (docs/results.md: chat agreement 86% -> 91%)"
[ -f "$E/$MIX/lm_head.safetensors" ] || $Q quant/mixed_int8.py "$Q4B_SRC" "$E/$TAG" "$E/$MIX" 0 16

echo "== 5. Core AI programs: 6 chunks (4+4+4+4+8+8 layers) + head; tree entries t2 t8 t12, prefill p64"
[ -f "$OUT/tree_i8x16/manifest.json" ] ||
  EXPORT_DIR=$E/$MIX $G logs/tree_build $P export/tree_build.py "$OUT/tree_i8x16" 0-3,4-7,8-11,12-15,16-23,24-31 2,8,12

echo "== 6. MTP drafter: export the MTP layer, pick the 65536-token draft vocabulary, build"
[ -f "$W/mtp_fp16.npz" ] || $X mtp/export.py "$Q4B_SRC" "$W/mtp_fp16.npz"
[ -f "$W/mtp_vocab.npy" ] || $P mtp/vocab.py 65536
if [ ! -f "$OUT/mtp_h64k/manifest.json" ]; then
  MTP_VOCAB=$W/mtp_vocab.npy $G logs/mtp_build $P export/mtp_build.py "$W/mtp_fp16.npz" "$OUT/mtp_h64k" 2,8,12
  $P -c "import numpy as np; np.save('$OUT/mtp_h64k/final_norm.npy', np.load('$W/mtp_fp16.npz')['final_norm'].astype(np.float16))"
fi

echo "== 7. first compile for the ANE, then compare every entry with t8"
$P fix_cache.py "$OUT/tree_i8x16"
$P check.py "$OUT/tree_i8x16"
echo "built $OUT (copy config.json, tokenizer files and embed_tokens_fp16.npy next to it to use it like the download)"
