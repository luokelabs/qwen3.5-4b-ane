"""Draft decoding and prompt-prefix caching on chat: ANE tree build vs MLX on the GPU. Output must not change.

    python eval/draft_chat.py ane <build dir> <out.json>
    python eval/draft_chat.py gpu <mlx model dir> <out.json>

1. (ANE) cost of one tree call by row count: chains of 1, 2, 4, 8, 12 rows, nothing committed.
2. The 12 chat prompts of greedy_cmp (thinking off), greedy up to N_GEN (128) tokens or EOS: plain vs draft.
   Draft = prompt lookup: the last 3 -> 1 output tokens are looked up in the prompt, then in the output so far, and
   the tokens that follow there are proposed (as tidy.py). ANE: one call per step, K known + D draft <= 8 rows.
   GPU: two calls per step (known, then draft on a saved state), as tidy.py.
3. Prefix cache: a fixed PREFIX (1800) token context (WikiText rows) + SUFFIX (64) new tokens. Time to the first
   token: full prefill vs restoring the state after the prefix and feeding only the suffix.
env: DMAX (7), N_GEN (128), REP (3)
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from greedy_cmp import PROMPTS, chat_ids, eos_ids  # noqa: E402
from paths import SRC_MODEL  # noqa: E402

mode, model, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
DMAX, N_GEN, REP = int(os.environ.get("DMAX", "7")), int(os.environ.get("N_GEN", "128")), int(os.environ.get("REP", "3"))
PREFIX, SUFFIX = int(os.environ.get("PREFIX", "1800")), int(os.environ.get("SUFFIX", "64"))
EOS = set(eos_ids(SRC_MODEL))
res = {"mode": mode, "model": model, "dmax": DMAX, "n_gen": N_GEN}

if mode == "ane":
    from tree_ane import Node, TreeModel
    m = TreeModel(model)
    res["lazy"] = m.lazy

    def reset_feed(ids):
        m.reset()
        lg, _ = m.feed(ids)
        return int(np.argmax(lg))

    def snap():
        return m.snapshot()

    def restore_feed(s, ids):
        m.restore(s)
        lg, _ = m.feed(ids)
        return int(np.argmax(lg))

    def step(known, draft):
        nodes = [Node(t, i - 1) for i, t in enumerate(known + draft)]
        k = len(known)
        lg, _ = m.run(nodes, 0 if m.lazy else k)
        return [int(np.argmax(lg[r])) for r in range(k - 1, k + len(draft))]

    def settle(known, right):
        if not m.lazy:
            return right
        m.accept(len(known) + len(right) - 1)
        return right[-1:]
else:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    mm, _ = load(model)
    st = {}

    def _snap(cs):
        return [list(c.cache) if hasattr(c, "cache") else c.offset for c in cs]

    def _put(cs, s):
        for c, v in zip(cs, s):
            if hasattr(c, "cache"):
                c.cache = list(v)
            else:
                c.offset = v

    def _prefill(ids):
        y = None
        for a in range(0, len(ids), 512):
            y = mm(mx.array(ids[a:a + 512])[None], cache=st["c"])
            mx.eval(y)
        return int(mx.argmax(y[0, -1]).item())

    def reset_feed(ids):
        st["c"] = make_prompt_cache(mm)
        return _prefill(ids)

    def snap():
        return (st["c"], _snap(st["c"]))

    def restore_feed(s, ids):
        st["c"] = s[0]
        _put(st["c"], s[1])
        return _prefill(ids)

    def step(known, draft):
        y = mm(mx.array(known)[None], cache=st["c"])
        first = mx.argmax(y[0, -1])
        if not draft:
            return [int(first.item())]
        saved = _snap(st["c"])
        y2 = mm(mx.array(draft)[None], cache=st["c"])
        rest = mx.argmax(y2[0], axis=-1)
        o = [int(first.item())] + [int(x) for x in rest.tolist()]
        _put(st["c"], saved)
        return o

    def settle(known, right):
        return right


def propose(out, src0, n):
    if n <= 0:
        return []
    for src in (src0, out[:-1]):
        for L in (3, 2, 1):
            if len(out) < L:
                continue
            suf = out[-L:]
            for i in range(len(src) - L, -1, -1):
                if src[i:i + L] == suf and i + L < len(src):
                    return src[i + L:i + L + n]
    return []


def generate(ids, use_draft):
    t0 = time.perf_counter()
    out = [reset_feed(ids)]
    t1 = time.perf_counter()
    known, calls, drafted, accepted = out[:], 0, 0, 0
    while len(out) < N_GEN and out[-1] not in EOS:
        draft = propose(out, ids, min(DMAX, 8 - len(known))) if use_draft else []
        pred = step(known, draft)
        calls += 1
        acc = 0
        while acc < len(draft) and pred[acc] == draft[acc]:
            acc += 1
        right = draft[:acc] + [pred[acc]]
        drafted += len(draft)
        accepted += acc
        out += right
        known = settle(known, right)
    t2 = time.perf_counter()
    out = out[:N_GEN]
    if EOS & set(out):
        out = out[:next(i for i, t in enumerate(out) if t in EOS) + 1]
    return out, (t1 - t0) * 1000, (t2 - t1) * 1000, calls, drafted, accepted


# 1. call cost by rows
if mode == "ane":
    rng = np.random.default_rng(0)
    ids = chat_ids(SRC_MODEL)[1][0]
    reset_feed(ids)
    rows = {}
    for n in (1, 2, 4, 8, 12):
        toks = [int(t) for t in rng.integers(1000, 50000, n)]
        ts = []
        for _ in range(25):
            t = time.perf_counter()
            m.run([Node(tk, i - 1) for i, tk in enumerate(toks)], 0)
            ts.append((time.perf_counter() - t) * 1000)
        rows[n] = round(statistics.median(ts[5:]), 2)
    res["call_ms_by_rows"] = rows
    print("call ms by rows", rows, flush=True)

# 2. chat: plain vs draft
prompts = chat_ids(SRC_MODEL)[1]
generate(prompts[0][:64], False)   # warm
items = []
for p, ids in zip(PROMPTS, prompts):
    row = {"prompt": p[:30], "prompt_tokens": len(ids)}
    toks = {}
    for name, use in (("plain", False), ("draft", True)):
        best = None
        for _ in range(REP):
            o, pf, dec, calls, dr, ac = generate(ids, use)
            if best is None or dec < best[2]:
                best = (o, pf, dec, calls, dr, ac)
        o, pf, dec, calls, dr, ac = best
        toks[name] = o
        row[name] = {"tokens": len(o), "decode_ms": round(dec, 1), "calls": calls,
                     "tok_s": round((len(o) - 1) / dec * 1000, 1), "drafted": dr, "accepted": ac}
    row["same"] = toks["plain"] == toks["draft"]
    row["speedup"] = round(row["plain"]["decode_ms"] / row["draft"]["decode_ms"], 2)
    items.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
pl = sum(r["plain"]["decode_ms"] for r in items)
dr = sum(r["draft"]["decode_ms"] for r in items)
nt = sum(r["plain"]["tokens"] - 1 for r in items)
res["chat"] = {"items": items, "all_same": all(r["same"] for r in items),
               "plain_tok_s": round(nt / pl * 1000, 1), "draft_tok_s": round(nt / dr * 1000, 1),
               "speedup_total": round(pl / dr, 2), "speedup_median": statistics.median(r["speedup"] for r in items),
               "tokens_per_call": round(nt / sum(r["draft"]["calls"] for r in items), 2)}
print("chat", {k: v for k, v in res["chat"].items() if k != "items"}, flush=True)

# 3. prefix cache
tr = np.load(ROOT / "work/ref_en/trace.npz")
seq = [int(t) for t in tr["ids"].reshape(-1)]
rows = []
for r in range(3):
    base = seq[r * 4096: r * 4096 + PREFIX + SUFFIX]
    pre, full = base[:PREFIX], base
    full_ms, cached_ms = [], []
    for _ in range(REP):
        t = time.perf_counter()
        a = reset_feed(full)
        full_ms.append((time.perf_counter() - t) * 1000)
    reset_feed(pre)
    s = snap()
    for _ in range(REP):
        t = time.perf_counter()
        b = restore_feed(s, full[PREFIX:])
        cached_ms.append((time.perf_counter() - t) * 1000)
    rows.append({"full_ms": round(min(full_ms), 1), "cached_ms": round(min(cached_ms), 1), "same_first_token": a == b})
res["prefix"] = {"prefix": PREFIX, "suffix": SUFFIX, "rows": rows}
print("prefix", res["prefix"], flush=True)
Path(out_path).write_text(json.dumps(res, indent=1, ensure_ascii=False))
