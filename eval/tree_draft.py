"""Tree drafts vs chain drafts on the ANE tree build, plus two checks. Greedy output must equal plain decoding.

    python eval/tree_draft.py <build dir> <out.json>

Draft sources are n-gram lookups (no extra model): the last 3 -> 1 output tokens are looked up in a source (the raw
transcript for tidy, the prompt for chat), then in the output so far.
  chain: the first match's continuation, up to DMAX (7) tokens: one path.
  tree : the continuations of every match (all suffix lengths, all positions, latest first), merged into a trie of
         up to ROWS (12) rows in one call (t12), depth <= 7; the longest right path is committed (accept_path).
Tests:
  1. call time split: Core AI plan.run vs the whole run() (host work in Python), by row count.
  2. tidy examples (examples/*.txt, prompt prefix cached for all): plain / chain / tree.
  3. the 12 chat prompts: plain / chain / tree; where an output differs from plain, the first differing step and the
     plain run's logit margin there (top-1 minus the other token, fp16 logits).
env: DMAX (7), ROWS (12), REP (3), N_GEN (128)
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
from tree_ane import Node, TreeModel  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

build, out_path = sys.argv[1], sys.argv[2]
DMAX, ROWS, REP, N_GEN = (int(os.environ.get(k, d)) for k, d in (("DMAX", "7"), ("ROWS", "12"), ("REP", "3"), ("N_GEN", "128")))
EOS = set(eos_ids(SRC_MODEL))
tok = Tokenizer.from_file(str(SRC_MODEL / "tokenizer.json"))
m = TreeModel(build)
assert m.lazy
res = {"build": build, "dmax": DMAX, "rows": ROWS}


class Timed:
    def __init__(self, p):
        self.p, self.ms = p, []

    def run(self):
        t = time.perf_counter()
        self.p.run()
        self.ms.append((time.perf_counter() - t) * 1000)


for T in m.e:
    m.e[T]["plan"] = Timed(m.e[T]["plan"])


def matches(out, src0):
    """Continuations after every match of the output's last 3 -> 1 tokens: (source 0 first, longer suffix first,
    latest position first)."""
    seen = []
    for src in (src0, out[:-1]):
        for L in (3, 2, 1):
            if len(out) < L:
                continue
            suf = out[-L:]
            for i in range(len(src) - L, -1, -1):
                if src[i:i + L] == suf and i + L < len(src):
                    c = tuple(src[i + L:i + L + DMAX])
                    if c not in seen:
                        seen.append(c)
    return seen


def chain_draft(out, src0, n):
    c = matches(out, src0)
    return list(c[0][:n]) if c and n > 0 else []


def tree_draft(out, src0, budget, depth):
    """Trie of continuations: list of (token, parent index in the trie or -1)."""
    nodes, kids = [], {}
    for c in matches(out, src0):
        par = -1
        for d, t in enumerate(c[:depth]):
            k = (par, t)
            if k in kids:
                par = kids[k]
                continue
            if len(nodes) >= budget:
                break
            nodes.append((t, par))
            kids[k] = par = len(nodes) - 1
        if len(nodes) >= budget:
            break
    return nodes


def margin(lg_row, a, b):
    r = lg_row.astype(np.float32)
    return float(r[a] - r[b])


def generate(ids, src0, mode, start_state=None, stop_nl=False, trace=None):
    """Greedy. mode: plain / chain / tree. trace: list to receive (logits row of each produced token) for plain."""
    if start_state is not None:
        m.restore(start_state[0])
        lg, _ = m.feed(ids[start_state[1]:])
    else:
        m.reset()
        lg, _ = m.feed(ids)
    out = [int(np.argmax(lg))]
    if trace is not None:
        trace.append(np.asarray(lg, np.float32).copy())
    known, calls, acc_tot = out[:], 0, 0
    done = lambda: (len(out) >= N_GEN or out[-1] in EOS or (stop_nl and "\n" in tok.decode(out[-8:])))  # noqa: E731
    while not done():
        K = len(known)
        if mode == "tree":
            draft = tree_draft(out, src0, ROWS - K, min(DMAX, 8 - K))
        elif mode == "chain":
            draft = [(t, i - 1) for i, t in enumerate(chain_draft(out, src0, min(DMAX, 8 - K)))]
        else:
            draft = []
        nodes = [Node(t, i - 1) for i, t in enumerate(known)] + [Node(t, K - 1 if p < 0 else K + p) for t, p in draft]
        lg, _ = m.run(nodes, 0)
        calls += 1
        p = int(np.argmax(lg[K - 1]))
        if trace is not None:
            trace.append(lg[K - 1].astype(np.float32).copy())
        path, right, cur = [], [], -1
        while True:
            nxt = next((i for i, (t, par) in enumerate(draft) if par == cur and t == p), None)
            if nxt is None:
                break
            path.append(K + nxt)
            right.append(p)
            cur = nxt
            p = int(np.argmax(lg[K + nxt]))
        right.append(p)
        acc_tot += len(path)
        m.accept_path(list(range(K)) + path)
        out += right
        known = [p]
    out = out[:N_GEN]
    e = next((i for i, t in enumerate(out) if t in EOS), None)   # a call can accept tokens past the end token
    return (out if e is None else out[:e + 1]), calls, acc_tot


# 1. call time split
ids0 = chat_ids(SRC_MODEL)[1][0]
m.reset()
m.feed(ids0)
rng = np.random.default_rng(0)
split = {}
for n in (1, 2, 8, 12):
    toks = [int(t) for t in rng.integers(1000, 50000, n)]
    tot = []
    for T in m.e:
        m.e[T]["plan"].ms = []
    for _ in range(25):
        t = time.perf_counter()
        m.run([Node(tk, i - 1) for i, tk in enumerate(toks)], 0)
        tot.append((time.perf_counter() - t) * 1000)
    T = next(t for t in m.Ts if t >= n)
    split[n] = {"run_ms": round(statistics.median(tot[5:]), 2), "plan_ms": round(statistics.median(m.e[T]["plan"].ms[5:]), 2)}
res["call_split"] = split
print("call split", split, flush=True)

# 2. tidy
T_ = (ROOT / "examples/prompt.txt").read_text().rstrip()
head = T_[:T_.index("{transcript}")]
pre = tok.encode(head[:head.rindex("\n") + 1], add_special_tokens=False).ids
m.reset()
m.feed(pre)
snap = (m.snapshot(), len(pre))
tidy = []
for f in sorted((ROOT / "examples").glob("[0-9].txt")):
    raw = f.read_text().strip()
    ids = tok.encode(T_.replace("{transcript}", raw), add_special_tokens=False).ids
    assert ids[:len(pre)] == pre
    raw_ids = tok.encode(raw, add_special_tokens=False).ids
    row, outs = {"file": f.name}, {}
    for mode in ("plain", "chain", "tree"):
        generate(ids, raw_ids, mode, snap, True)
        ts = []
        for _ in range(REP + 2):
            t = time.perf_counter()
            o, calls, acc = generate(ids, raw_ids, mode, snap, True)
            ts.append((time.perf_counter() - t) * 1000)
        outs[mode] = tok.decode(o).split("\n")[0].strip()
        row[mode] = {"ms": round(statistics.median(ts), 1), "tokens": len(o), "calls": calls}
    row["same"] = len(set(outs.values())) == 1
    row["text"] = outs["plain"]
    tidy.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
res["tidy"] = tidy

# 3. chat
chat = []
for pr, ids in zip(PROMPTS, chat_ids(SRC_MODEL)[1]):
    row, toks = {"prompt": pr[:24]}, {}
    trace = []
    for mode in ("plain", "chain", "tree"):
        best = None
        for r in range(REP):
            t = time.perf_counter()
            o, calls, acc = generate(ids, ids, mode, trace=trace if (mode == "plain" and r == 0) else None)
            ms = (time.perf_counter() - t) * 1000
            if best is None or ms < best[0]:
                best = (ms, o, calls, acc)
        ms, o, calls, acc = best
        toks[mode] = o
        row[mode] = {"ms": round(ms, 1), "tokens": len(o), "calls": calls, "tok_per_call": round(len(o) / max(calls, 1), 2)}
    for mode in ("chain", "tree"):
        a, b = toks["plain"], toks[mode]
        if a != b:
            i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
            if i < len(trace) and i < min(len(a), len(b)):
                row[f"{mode}_diverge"] = {"step": i, "plain_tok": a[i], "other_tok": b[i],
                                          "plain_margin": round(margin(trace[i], a[i], b[i]), 3),
                                          "plain_top": [int(x) for x in np.argsort(-trace[i])[:3]]}
            else:
                row[f"{mode}_diverge"] = {"step": i, "note": "length only"}
    row["same_chain"], row["same_tree"] = toks["plain"] == toks["chain"], toks["plain"] == toks["tree"]
    chat.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
res["chat"] = chat
for mode in ("plain", "chain", "tree"):
    res[f"chat_{mode}_ms"] = round(sum(r[mode]["ms"] for r in chat), 1)
print("chat total ms", {k: v for k, v in res.items() if k.startswith("chat_")}, flush=True)
Path(out_path).write_text(json.dumps(res, indent=1, ensure_ascii=False))
