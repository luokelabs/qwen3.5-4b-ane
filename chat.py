"""Chat with Qwen3.5-4B on the Apple Neural Engine: greedy, thinking off, the model's own MTP head drafting a small
token tree that the main model verifies in one call (the output is the main model's greedy output).

    .venv/bin/python chat.py "用三句话介绍一下苹果的神经网络引擎"
    .venv/bin/python chat.py "Write a haiku about autumn" --draft none        # plain decoding, for comparison
options: --draft tree2-1-1 (default; Mac) | tree3-2-1 (best on iPhone) | chain3 | none, --max new tokens (512),
         --model the folder scripts/download.sh fetched (models/Qwen3.5-4B-CoreAI-ANE)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("prompt")
ap.add_argument("--draft", default="tree2-1-1")
ap.add_argument("--max", type=int, default=512)
ap.add_argument("--model", default=str(ROOT / "models/Qwen3.5-4B-CoreAI-ANE"))
args = ap.parse_args()
model = Path(args.model).resolve()
os.environ.setdefault("Q4B_SRC", str(model))       # config.json, tokenizer and embed_tokens_fp16.npy come from here
sys.path[:0] = [str(ROOT), str(ROOT / "mtp")]
from tokenizers import Tokenizer  # noqa: E402
from tree_ane import Node, TreeModel  # noqa: E402

EOS = {248046, 248044}                              # <|im_end|>, <|endoftext|>
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
text = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ids = tok.encode(text, add_special_tokens=False).ids
t0 = time.perf_counter()
m = TreeModel(model / "tree_i8x16")
M, widths = None, []
if args.draft != "none":
    from mtp_ane import MTPAne
    M = MTPAne(model / "mtp_h64k", m.emb)
    widths = [1] * int(args.draft[5:]) if args.draft.startswith("chain") else [int(w) for w in args.draft[4:].split("-")]
print(f"[loaded in {time.perf_counter() - t0:.1f} s; the first run compiles for the ANE and takes minutes]", file=sys.stderr)
n_max = min(args.max, m.KV - len(ids) - 16)


def grow(y_last):
    """draft tree [(token, parent index or -1)]: level d holds widths[d] children of the best node of level d-1 and one
    child of each other node; one MTP call per level, its built-in head gives the next level's candidates"""
    nodes, depth, hn, ys = [], [], [], None
    tops, lvl = M.top([M.last_row], widths[0]), [-1]
    for d, w in enumerate(widths):
        new = []
        for j, par in enumerate(lvl):
            for t in tops[j][:(w if j == 0 else 1)]:
                nodes.append((int(t), par))
                depth.append(d + 1)
                hn.append(y_last if par < 0 else ys[par])
                new.append(len(nodes) - 1)
        if d == len(widths) - 1:
            break
        ys = M.tree([t for t, _ in nodes], [p for _, p in nodes], np.stack(hn), depth)
        tops, lvl = M.top(new, widths[d + 1]), new
    return nodes


t1 = time.perf_counter()
m.reset()
m.keep_hidden, m.hid = M is not None, []
lg, _ = m.feed(ids)
m.keep_hidden = False
out = [int(np.argmax(lg))]
if M is not None:
    M.reset()
    y_last = M.commit(np.concatenate(m.hid), list(ids[1:]) + out)[-1]
t2 = time.perf_counter()
shown, calls = "", 0
while len(out) < n_max and out[-1] not in EOS:
    draft = grow(y_last) if M is not None else []
    lg, _ = m.run([Node(out[-1], -1)] + [Node(t, 0 if p < 0 else 1 + p) for t, p in draft], 0)
    calls += 1
    p, path, right, cur = int(np.argmax(lg[0])), [0], [], -1
    while True:                                     # longest drafted path the main model agrees with
        nxt = next((i for i, (t, par) in enumerate(draft) if par == cur and t == p), None)
        if nxt is None:
            break
        path.append(1 + nxt)
        right.append(p)
        cur, p = nxt, int(np.argmax(lg[1 + nxt]))
    right.append(p)
    hr = m.hidden(path) if M is not None else None
    m.accept_path(path)
    if M is not None:
        y_last = M.commit(hr, right)[-1]
    if any(t in EOS for t in right):                # stop at the end-of-turn token, drop what was accepted after it
        right = right[:next(i for i, t in enumerate(right) if t in EOS) + 1]
    out += right
    s = tok.decode([t for t in out if t not in EOS])
    if not s.endswith("�"):                    # wait for the rest of a split UTF-8 character
        print(s[len(shown):], end="", flush=True)
        shown = s
t3 = time.perf_counter()
print(f"\n[prompt {len(ids)} tok in {t2 - t1:.2f} s; {len(out) - 1} tok in {t3 - t2:.2f} s = {(len(out) - 1) / (t3 - t2):.1f} tok/s,"
      f" {(len(out) - 1) / max(calls, 1):.2f} tok per main-model call]", file=sys.stderr)
