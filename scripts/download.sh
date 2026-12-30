#!/bin/bash
# Download the converted ANE model (~4.3 GB) into ./models.
#   scripts/download.sh [--src] [--gpu]
#     --src   also the source checkpoint Qwen/Qwen3.5-4B (bf16, ~9 GB): needed to rebuild (scripts/build.sh) and for
#             the MTP weights of the GPU comparison (mtp/export.py)
#     --gpu   also mlx-community/Qwen3.5-4B-4bit, the MLX model of the GPU comparison
# If a download stalls, stop it and rerun: files already fetched are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
ANE_REPO=${ANE_REPO:-luokelabs/Qwen3.5-4B-CoreAI-ANE}
HF=.venv/bin/hf; [ -x "$HF" ] || HF=hf
"$HF" download "$ANE_REPO" --local-dir models/Qwen3.5-4B-CoreAI-ANE
for a in "$@"; do case $a in
  --src) "$HF" download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B;;
  --gpu) "$HF" download mlx-community/Qwen3.5-4B-4bit --local-dir models/Qwen3.5-4B-4bit;;
  *) echo "unknown option $a" >&2; exit 2;;
esac; done
cat <<'MSG'

done. Try:
  .venv/bin/python chat.py "用三句话介绍一下苹果的神经网络引擎"
MSG
