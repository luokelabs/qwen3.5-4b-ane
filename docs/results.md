# Results

All numbers: greedy decoding, thinking mode off, 4-bit models on both sides, reference = the bf16 original. Mac = Mac mini
M6 32 GB (macOS 27.0.1), phone = iPhone 17 Pro Max (A19 Pro, iOS 27.2). The full Chinese write-up with every intermediate
step is [results_zh.md](results_zh.md).

## 1. Quality

| Build | KL to bf16, WikiText-2 / Chinese Wikipedia | top-1, English / Chinese | Chat token agreement |
|---|---|---|---|
| GPU: MLX 4-bit (mlx_lm default, group 64) | 0.079 / 0.074 | 86.1% / 84.2% | 90.3% |
| ANE A: GPTQ, WikiText + Chinese calibration only | 0.080 / 0.085 | 87.4% / 84.9% | 80.9% |
| ANE B: + chat calibration rows, layers 0–7 8-bit | 0.075 / 0.070 | 87.5% / 85.7% | 86.4% |
| **ANE C (released): + layers 0–15 8-bit** | **0.060 / 0.058** | **89.0% / 87.2%** | **90.7%** |
| ANE, round to nearest (no GPTQ) | 0.153 (short set) | – | 86.5% |

- KL / top-1: token by token against bf16 on 16 × 1024 English and 16 × 1024 Chinese tokens.
- Chat token agreement: 12 chat prompts (Chinese, English, code, SQL, math, JSON), the bf16 greedy reply teacher-forced,
  share of steps whose top-1 equals bf16's.
- The same weights simulated on the GPU give the same numbers as the ANE (B: identical KL and agreement), so the gaps
  come from quantization, not from the ANE.
- Finer 4-bit formats do not help on the ANE: int4 with per-32/64/128 group scales, and LUTs with input-direction block
  scales, all fall back to the CPU. Only per-output-row formats stay on the ANE, so quality is recovered with 8-bit layers.

## 2. Mac mini M6: speed, energy, memory (no drafts)

1900-token prompt, 128 decode steps, 3 runs. Energy: whole machine (SMC), idle 8.2 W.

| | Prefill | Decode | Energy per token (whole / net of idle) | Extra memory (peak) | Disk |
|---|---|---|---|---|---|
| GPU MLX 4-bit | 2165 tok/s | 50.1 tok/s | 0.70 / 0.54 J | 3.83 GB | 2.2 GB |
| ANE A (all 4-bit) | 1431 tok/s | 52.2 tok/s | 0.52 / 0.34 J | 3.30 GB | 2.0 GB |
| ANE B | 1395 tok/s | 46.0 tok/s | 0.57 / 0.39 J | 3.48 GB | 2.4 GB |
| **ANE C (released)** | 1313 tok/s | 39.8 tok/s | 0.64 / 0.43 J | 3.62 GB | 2.8 GB |

All programs run 100% on the ANE. ANE weights are not charged to the process (0.18 GB), so memory is the whole-machine increase.

## 3. MTP drafts (the main result)

The MTP layer is its own Core AI program (INT8, 289 MB) with a built-in head over the 65,536 most frequent tokens. Each
step it grows a small token tree (one MTP call per level); the main model verifies the whole tree in one call and the host
commits the longest path it agrees with. GPU baseline: MLX 4-bit main model + bf16 MTP layer, chains only (a miss means
restoring the DeltaNet state and feeding the accepted tokens again).

### Mac mini M6, 12 chats, 128 tokens each

| | Decode tok/s | Tokens per main call | Energy per token (whole / net) |
|---|---|---|---|
| ANE, no drafts | 39.9 | 1.0 | 630 / 414 mJ |
| ANE + MTP chain of 3 | 68.6 | 2.40 | 385 / 256 mJ |
| **ANE + MTP tree 2-1-1** | **73.4 (1.84×)** | 2.62 | **362 / 243 mJ** |
| GPU, no drafts | 51.6 | 1.0 | 560 / 395 mJ |
| GPU + MTP, 1 draft | 56.6 | 1.30 | 572 / 421 mJ |
| GPU + MTP, 2 drafts (GPU best) | 60.4 | 1.54 | 593 / 452 mJ |
| GPU + MTP, 3 drafts | 51.4 | 1.45 | 619 / 453 mJ |

### Mac mini M6, long prompts (4 WikiText passages of ~1700 tokens + "summarize", 128 tokens; energy includes prefill)

| | Decode tok/s | Tokens per main call | Energy per token (net) |
|---|---|---|---|
| ANE, no drafts | 40.0 | 1.0 | 642 mJ |
| ANE + MTP tree 2-1-1 | 71.0 | 2.55 | 536 mJ |
| ANE + MTP tree 3-2-1 | 71.4 | 2.76 | 510 mJ |
| GPU, no drafts | 50.2 | 1.0 | 658 mJ |
| GPU + MTP, 1 draft | 57.7 | – | 679 mJ |

### iPhone 17 Pro Max, 12 chats

| | Decode tok/s | Tokens per main call | Main / draft ms per step |
|---|---|---|---|
| No drafts | 18.2 | 1.0 | 49.3 / 0 |
| MTP chain of 3 | 31.8 | 2.40 | 51.2 / 15.1 |
| MTP tree 2-1-1 | 32.9 | 2.61 | 52.5 / 16.7 |
| **MTP tree 3-2-1** | **34.0 (1.87×)** | 2.83 | 55.6 / 17.0 |

| iPhone 17 Pro Max | No drafts | MTP tree 3-2-1 |
|---|---|---|
| Net energy per token (unplugged, Power Profiler, 2 rounds each) | 420 mJ (40 J per chat) | **216 mJ (20 J, −49%)** |
| Long prompt (~1700 tokens) decode | 18.9 tok/s | **35.1 tok/s (1.86×)** |
| App memory peak (long prompt, MTP loaded) | 3.06 GB | 3.36 GB |

- **On the ANE, MTP pays twice:** ~1.85× faster and 40–50% less energy per token, because verifying a few more rows
  costs the main model almost nothing while the number of main-model calls drops by ~60%.
- **On the GPU it helps little:** at most +17% and more energy per token. In the end the ANE with MTP is 22% faster than
  the GPU's best and uses ~45% less net energy per token.
- **Draft shape:** 2-1-1 on the Mac, 3-2-1 on the iPhone (a phone step costs ~50 ms either way, so a wider tree is free).
- **Memory:** +0.2 GB on the Mac (whole machine 3.88 → 4.09 GB), +0.01 GB app peak on the iPhone for chats.
- **Same output:** 9–10 of 12 chats are identical to no-draft decoding; the others split where the top two candidates
  tie (1–2 fp16 ulps on the ANE; a gap of 0–0.125 in bf16 on the GPU). Feeding the MTP layer its normalized or raw output
  gives the same acceptance (2.44 vs 2.50 tokens per call); with the MTP layer on the CPU instead it reaches only 43.5 tok/s.

## 4. iPhone 17 Pro Max without drafts (C build vs MLX Swift 4-bit)

| | ANE C | GPU MLX 4-bit |
|---|---|---|
| Chat token agreement (1109 tokens) | **90.71%** | 90.35% |
| Prefill, 512 / 1900-token prompt | **695 / 691 tok/s** | 231 / 266 tok/s |
| Decode after 512 / 1900 | **19.2 / 19.2 tok/s** | 13.4 / 12.1 tok/s |
| App memory, loaded / peak | 3.28 / 3.29 GB | 2.83 / 4.84 GB |
| Net energy per token | **467 / 418 mJ** | 614 / 583 mJ |
| Load | first ~1.5 min (on-device compile), then 5.8 s | 0.3 s |

The phone's 12 ANE generations are token-identical to the M6's. A phone step is ANE-bound: 47 ms on the ANE (2.8 GB of
weights per step ≈ 60 GB/s) against 5.4 ms of Swift state update.

## 5. Prompt-lookup drafts and prefix cache

| | ANE C | GPU MLX 4-bit |
|---|---|---|
| Prefix cache, 1800-token prefix + 64 new tokens, time to first token (Mac) | 1.46 s → **50 ms** | 1.1–1.2 s → 48 ms |
| Same on the iPhone | 2.9 s → **0.1 s** | – |
| Dictation cleanup (4 sentences), plain → prompt-lookup draft + prefix cache | 585–733 → **137–284 ms** | 457–523 → 182–258 ms |
| Chats with prompt-lookup drafts | 39.9 → 41.4 tok/s | 50.4 → 38.7 tok/s |

Copying text from the prompt rarely matches in chat (1.1 tokens per call), and a tree of lookup candidates is no better
than a chain; MTP drafts are what make the difference.
