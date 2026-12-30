# Engineering notes

## Layout of the release

```
Qwen3.5-4B-CoreAI-ANE/
  tree_i8x16/                 main model, build "C": 4-bit GPTQ, layers 0-15 INT8
    chunk_L00-03 ... chunk_L12-15.aimodel   4 layers each (the INT8 layers are larger)
    chunk_L16-23, chunk_L24-31.aimodel      8 layers each
    head.aimodel                            final norm + LM head in 8 parts (logits, per-part max / sum exp)
    manifest.json                           entries (t2 t8 t12, prefill p64), KV rows (2048), DeltaNet / attention layers
  mtp_h64k/                   MTP drafter: fc + one gated attention layer + mtp.norm, INT8, entries t2 t8 t12,
    mtp.aimodel, manifest.json              head over 65,536 tokens in 2 parts (manifest "vocab": their token ids)
    final_norm.npy                          the main model's final-norm weight (MTP reads the normalized main hidden)
  embed_tokens_fp16.npy       (248320, 2560) token embeddings, memory-mapped by the runtimes
  config.json, tokenizer files, chat_template.jinja
```

Layers 3, 7, 11, ... are attention, the others Gated DeltaNet. Programs of 12 or more layers fail at run time, and the
INT8 layers double their chunk size, hence 4-layer chunks there.

## One step with MTP drafts

1. The MTP program has the history of committed positions (its own KV, 2048 rows). Its input for a position is the main
   model's hidden state there (multiplied by the final-norm weight; the MTP's pre-norm makes the scale irrelevant) and
   the embedding of the next token. Its output `yn = mtp.norm(y)` feeds the built-in draft head and, for the next level,
   the child rows (`hn`).
2. Draft tree: level 1 = top-w of the last committed row; each next level = one MTP call over the tree so far (rows see
   their ancestors through `anc`, nothing is kept), top-1 children for all but the best node.
3. The main model runs `[newest token ; draft tree]` in one tree call with commit 0, the host walks the tree with the main
   model's argmax, gathers the accepted path's rows (`accept_path`) and folds them into the DeltaNet states.
4. The accepted rows' hidden states are committed to the MTP history in one MTP call.

On the M6 a step is ~26 ms main + ~8–10 ms MTP; on the iPhone ~52 ms + ~16 ms.

## Pitfalls specific to the 4B

- **Head order.** Query group size = number of KV heads = 4: a reshape in Forge's export swapped two equal axes and every
  attention layer mixed heads (KL 0.96). Fixed by `patches/anemll-forge/0001-head-major-attention.diff`.
- **T = 32 miscompiles** on the M6 ANE (argmax 0/6), so only t2 / t8 / t12 and p64 are built. T = 1 and T = 16 were
  already known to be wrong there.
- **Head GPTQ on a 36 GB Mac runs out of memory with MPS**: `quant/head_gptq.py` does the head alone on the CPU (~2 min).
- **Low disk → nilError.** Below ~15 GB free macOS evicts compiled programs; `fix_cache.py <build dir>` removes the stale
  cache entries.
- **The MTP head must not be the full vocabulary.** Running the main build's 248k head three times per step cost 9–15 ms
  on the M6; the 65,536-token head inside the MTP program costs a fraction of that and lowers acceptance only slightly
  (2.53 → 2.40 tokens per call for a chain of 3).
- **CPU MTP.** numpy promotes to float64 on a numpy-scalar scale (190 ms per call) and multi-row gemm is ~3× slower than
  gemv on Accelerate; even fixed, the CPU drafter reaches only 43.5 tok/s overall. Hence the ANE program.
