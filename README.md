# Qwen3.5-4B on the Apple Neural Engine

Run **Qwen3.5-4B** (Gated DeltaNet + gated attention, thinking off) on the **Apple Neural Engine (ANE)** of a Mac or an
iPhone through Core AI, with the model's own **MTP head drafting a token tree** that the main model verifies in one call.
Weights are 4-bit GPTQ with the first 16 layers in INT8; chat quality matches MLX 4-bit on the GPU. With MTP drafts,
decoding is about **1.85× faster than without, on the Mac (73 tok/s) and on the iPhone 17 Pro Max (34 tok/s)**, at
40–50% less energy per token.

> Research release from Luoke Labs. Not yet used in our products; no support or update guarantees.

[中文说明](README_zh.md) · Model weights: [Hugging Face](https://huggingface.co/luokelabs/Qwen3.5-4B-CoreAI-ANE) ·
Results: [docs/results.md](docs/results.md) ([中文完整版](docs/results_zh.md)) · Notes: [docs/engineering_notes.md](docs/engineering_notes.md) ·
Sister projects: [qwen3.5-0.8b-ane](https://github.com/luokelabs/qwen3.5-0.8b-ane), [qwen3.5-9b-ane](https://github.com/luokelabs/qwen3.5-9b-ane), [qwen3-asr-ane](https://github.com/luokelabs/qwen3-asr-ane)

| Mac mini M6 32 GB, 12 chats × 128 tokens | ANE (this repo) + MTP | GPU, MLX 4-bit + MTP (best) | GPU, MLX 4-bit |
|---|---|---|---|
| Chat token agreement with bf16 | **90.7%** | 90.3% | 90.3% |
| Decode | **73.4 tok/s** | 60.4 tok/s | 51.6 tok/s |
| Decode after a ~1700-token prompt | **71.4 tok/s** | 57.7 tok/s | 50.2 tok/s |
| Energy per token, net of idle | **243 mJ** | 452 mJ | 395 mJ |
| Memory (whole-machine increase) | 4.1 GB | – | 3.8 GB |
| Prefix cache: 1800-token prefix, time to first token | **50 ms** (1.46 s without) | – | 48 ms |

| iPhone 17 Pro Max (A19 Pro), 12 chats | ANE + MTP tree 3-2-1 | ANE, no drafts | GPU, MLX Swift 4-bit |
|---|---|---|---|
| Decode | **34.0 tok/s** | 18.2 tok/s | 13.9 tok/s |
| Decode after a ~1700-token prompt | **35.1 tok/s** | 18.9 tok/s | – |
| Prefill (1900-token prompt) | 691 tok/s | 691 tok/s | 266 tok/s |
| Net energy per token (unplugged) | **216 mJ** | 420 mJ | 583–614 mJ |
| App memory peak | 3.1–3.4 GB | 3.3 GB | 4.8 GB |

Greedy decoding; with drafts the output is the main model's greedy output (9–10 of 12 chats token-identical, the rest
split at fp16 near-ties). Methods and the full tables: [docs/results.md](docs/results.md).

## What is in here

- `chat.py`: chat from the command line with MTP drafts (`--draft none` for plain decoding).
- `tree_ane.py`: the runtime over the [ANEMLL Forge](https://github.com/Anemll/anemll-forge) Swift bridge: one call takes a
  token *tree*; the call leaves the state alone and returns what each row adds to the DeltaNet states, and the host commits
  the path that turned out right (`fold.c`). KV history and recurrent states live on the host, so a prompt prefix is
  cached by copying the small recurrent states.
- `mtp/mtp_ane.py`: the MTP drafter on the ANE; `mtp/draft.py`: the Mac benchmark of draft shapes; `mtp/gpu_mtp.py`:
  the MLX GPU baseline with MTP drafts.
- `export/tree_build.py`, `export/mtp_build.py`: the model rewrites and Core AI export of the main model and of the MTP layer.
- `quant/`: calibration rows (WikiText-2, Chinese Wikipedia, bf16 chat answers), 4-bit GPTQ of the layers and of the head,
  8-bit layers 0–15.
- `eval/`: quality against bf16 (KL, top-1, chat agreement), speed, power, prompt-lookup drafts, MTP acceptance.
- `ios/`: the iPhone test app (Swift, Core AI called directly): quality, speed, MTP drafts, energy windows for
  Instruments' Power Profiler.
- `scripts/`: setup, download, the full rebuild (`build.sh`), a memory watchdog for heavy jobs.

## Requirements

- Apple silicon Mac with macOS 27 (Core AI) and an ANE that takes the model: measured on a Mac mini M6. **An M3 Pro
  does not run it on the ANE** (its compiler rejects the wide grouped convolution).
  iPhone: tested on the 17 Pro Max with iOS 27 (`ios/`).
- Xcode 27 command line tools, Python 3.13 (`brew install python@3.13`, or have [uv](https://docs.astral.sh/uv/) installed).
- ~4.3 GB for the model plus a few GB for the Core AI compile cache. Keep 15+ GB of disk free: when the disk runs low,
  macOS evicts compiled programs and loading fails with `nilError` (run `fix_cache.py <build dir>`).

## Quick start

```bash
git clone https://github.com/luokelabs/qwen3.5-4b-ane && cd qwen3.5-4b-ane
scripts/setup.sh                 # venv, ANEMLL Forge at the tested commit + our patch, Swift bridge
scripts/download.sh              # ANE model (~4.3 GB) into ./models
.venv/bin/python chat.py "用三句话介绍一下苹果的神经网络引擎"
.venv/bin/python chat.py "Explain the difference between TCP and UDP" --draft none
```

The first load compiles the programs for the ANE (a few minutes, once per macOS build); later loads take seconds.

From Python:

```python
from tree_ane import Node, TreeModel
m = TreeModel("models/Qwen3.5-4B-CoreAI-ANE/tree_i8x16")
logits, _ = m.feed(prompt_ids)                    # commit a prompt (p64 prefill blocks + t8 chains)
lg, _ = m.run([Node(t, i - 1) for i, t in enumerate([last] + draft)], 0)   # verify a draft chain, nothing committed
m.accept_path([0, 1, 2])                          # commit the rows that were right
s = m.snapshot(); m.restore(s)                    # prefix cache
```

Benchmarks like the tables (GPU side: `scripts/setup.sh --gpu`, `scripts/download.sh --gpu --src`, then `mtp/export.py`):

```bash
MTP=ane MTP_BUILD=models/Qwen3.5-4B-CoreAI-ANE/mtp_h64k MODES=plain,chain3,tree2-1-1,tree3-2-1 \
  .venv/bin/python mtp/draft.py models/Qwen3.5-4B-CoreAI-ANE/tree_i8x16 logs/mtp_ane.json
PSET=long ...                                     # the same on ~1700-token prompts
.venv-mlx/bin/python mtp/gpu_mtp.py models/Qwen3.5-4B-4bit logs/mtp_gpu.json
.venv/bin/python check.py models/Qwen3.5-4B-CoreAI-ANE/tree_i8x16    # every entry against t8; run on a new chip
```

## How it works

- **Tree entries.** A call on the ANE has a fixed cost (24–28 ms on the M6 for 1 to 12 rows), so one call takes a token
  tree of up to 12 rows. The ancestor matrix replaces the causal triangle in the chunked delta rule and in the attention
  mask, and the short convolution reads its three previous tokens through per-row selections; every branch gets the
  result it would get as a plain sequence. Entries `t2 t8 t12` and a prefill entry `p64`.
- **Commit after the call.** A call returns `kh / vn / cum` per row and the host folds the accepted path into the
  DeltaNet states, so a rejected draft costs nothing to undo and an accepted one never runs again. On the GPU the
  DeltaNet state cannot be trimmed: verifying a draft means restoring and re-feeding, which is why MTP helps the GPU little.
- **MTP drafter on the ANE.** Qwen3.5-4B ships one MTP layer (fc + one gated attention layer). It is a separate INT8
  program with a built-in head over the 65,536 most frequent tokens (covering ~94% of chat tokens), so a draft level is a
  single ANE call (5–10 ms on the M6) instead of a 248k-vocabulary head. On the CPU the same layer is too slow (43.5 tok/s
  overall).
- **Quantization.** GPTQ with one 16-entry LUT per matrix and a scale per output row; attention k / v INT8. Calibration:
  16 WikiText + 16 Chinese Wikipedia + 32 rows of bf16 chat answers (WikiText-only calibration lost 9 points of chat
  agreement). Layers 0–15 in INT8 per channel lift chat agreement from 86% to 91%. Finer 4-bit formats (group scales)
  fall back to the CPU on the ANE.
- **Head order fix.** In the 4B, the query group size equals the number of KV heads (4); Forge's export swapped those two
  equal axes (KL 0.96). `patches/anemll-forge/0001-head-major-attention.diff` fixes it; `setup.sh` applies it.

More in [docs/engineering_notes.md](docs/engineering_notes.md).

## Limitations

- Measured on one Mac mini M6 32 GB (macOS 27.0.1) and one iPhone 17 Pro Max (iOS 27.2). Other chips are untested; an
  M3 Pro does not run it on the ANE. Run `check.py` on any new chip or macOS build.
- KV history of 2048 rows (prompt + reply). Greedy decoding only (draft verification is exact for greedy).
- The draft head knows 65,536 tokens; rarer tokens are never drafted (the main model still produces them).
- `T = 32` compiles wrongly for the 4B on the M6 ANE and is not built; chains deeper than 8 rows in one call lose fp16
  precision, so the runtime splits them.
- The repository's build chain (`scripts/build.sh`) lists the steps the released weights were made with; it was not run
  end to end from an empty folder.

## Reproducing the weights

`scripts/setup.sh --gptq --gpu`, `scripts/download.sh --src`, then `scripts/build.sh`: calibration rows, chat answers
from bf16 (MLX), GPTQ of the layers and the head, INT8 layers 0–15, Core AI export of the main model and the MTP drafter,
first compile and checks.

## License and credits

Code: Apache-2.0. Model weights: derived from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0,
Copyright Alibaba Cloud). The Core AI layer builder, GPTQ and the Swift bridge come from
[ANEMLL Forge](https://github.com/Anemll/anemll-forge) (MIT), fetched by `scripts/setup.sh`. See [NOTICE](NOTICE).
