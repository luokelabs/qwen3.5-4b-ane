"""Chat decoding on the ANE tree build with MTP drafts (MTP layer on the host CPU, vocabulary head = the build's own
ANE head program). Greedy; the output should equal plain decoding (up to fp16 near-ties).

    python mtp/draft.py <build dir> <out.json>
    MTP=ane MTP_BUILD=models/Qwen3.5-4B-CoreAI-ANE/mtp_h64k MODES=plain,tree2-1-1 \
        .venv/bin/python mtp/draft.py models/Qwen3.5-4B-CoreAI-ANE/tree_i8x16 logs/mtp.json

Each step: one main tree call = [newest token ; draft tree], the longest right path is committed (accept_path), the
MTP history takes the committed rows' hidden states, and the next draft tree is grown from the MTP output:
  chain D   : top-1 at each of D levels.
  tree W    : level widths, e.g. "3,2,1" = 3 children of the root; the best of them gets 2 children, the others 1;
              then 1 child each (11 rows); the head runs once per level on all of that level's rows.
env: MODES ("plain,chain3,chain5,tree3-2-1"), N_GEN (128), REP (2), REC ("norm": MTP recursion feeds mtp.norm(y);
     "raw": y), MTP_NPZ (work/mtp_fp16.npz)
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
sys.path.insert(0, str(ROOT / "mtp"))
from greedy_cmp import PROMPTS, chat_ids, eos_ids  # noqa: E402
from mtp_host import MTPHost, rms  # noqa: E402
from paths import SRC_MODEL  # noqa: E402
from tree_ane import Node, TreeModel  # noqa: E402

build, out_path = sys.argv[1], sys.argv[2]
MODES = os.environ.get("MODES", "plain,chain3,chain5,tree3-2-1").split(",")
N_GEN, REP, REC = int(os.environ.get("N_GEN", "128")), int(os.environ.get("REP", "2")), os.environ.get("REC", "norm")
EOS = set(eos_ids(SRC_MODEL))
m = TreeModel(build)
BACKEND = os.environ.get("MTP", "host")                 # host: numpy CPU; ane: Core AI program (MTP_BUILD dir)
if BACKEND == "ane":                                    # MTP_BUILD: e.g. models/Qwen3.5-4B-CoreAI-ANE/mtp_h64k
    from mtp_ane import MTPAne
    MA = MTPAne(os.environ["MTP_BUILD"], m.emb)
    FW = MA.fw
else:                                                   # MTP_NPZ from mtp/export.py
    M = MTPHost(os.environ.get("MTP_NPZ", ROOT / "work/mtp_fp16.npz"), m.emb)
    FW = M.final
T_ = {"main": 0.0, "head": 0.0, "mtp": 0.0}


def head_top(Y, k):
    """MTP outputs Y (n, H) -> top-k token ids per row, through the ANE head (its final norm cancels up to a row
    scale: feed mtp.norm(y) / final_norm_weight, rescaled to rms 1)."""
    t = time.perf_counter()
    X = (Y if BACKEND == "ane" else M.head_in(Y)) / FW
    X /= np.sqrt((X * X).mean(-1, keepdims=True))
    lg = m.head_logits(X.astype(np.float32))
    if k == 1:
        r = np.argmax(lg, -1)[:, None]
    else:
        r = np.argpartition(-lg.astype(np.float32), k, axis=-1)[:, :k]
        r = np.take_along_axis(r, np.argsort(-np.take_along_axis(lg.astype(np.float32), r, -1), -1), -1)
    T_["head"] += time.perf_counter() - t
    return r


def rec_in(Y):
    return M.head_in(Y) if REC == "norm" else Y


def grow(y_last, mode):
    """Draft tree [(token, parent index or -1)] from the MTP output after the newest token."""
    if mode.startswith("chain"):
        widths = [1] * int(mode[5:])
    else:
        widths = [int(w) for w in mode[4:].split("-")]
    nodes, kv = [], []                       # kv: per node its own (k, v) from spec (None for leaves)
    lvl_rows, lvl_y = [-1], y_last[None]     # parents of the next level and their MTP outputs
    anc = {-1: []}
    for d, w in enumerate(widths):
        tops = head_top(lvl_y, w)
        new = []
        for j, par in enumerate(lvl_rows):
            take = w if j == 0 else 1        # the best-ranked parent gets w children, the others one
            for t in tops[j][:take]:
                nodes.append((int(t), par))
                new.append(len(nodes) - 1)
        if d == len(widths) - 1:
            break
        t = time.perf_counter()
        par_y = {p: lvl_y[i] for i, p in enumerate(lvl_rows)}
        X = np.stack([np.concatenate([rms(M.emb[[nodes[r][0]]].astype(np.float32), M.nE)[0],
                                      rms(rec_in(par_y[nodes[r][1]][None]), M.nH)[0]]) for r in new]) @ M.fc
        Y, kvs = M.spec(X, d + 1, [anc[nodes[r][1]] for r in new])
        for r, kv_ in zip(new, kvs):
            anc[r] = anc[nodes[r][1]] + [kv_]
        T_["mtp"] += time.perf_counter() - t
        lvl_rows, lvl_y = new, Y
    return nodes


def grow_ane(yn_last, mode):
    if MA.parts:
        return grow_ane_head(yn_last, mode)
    return grow_ane_full(yn_last, mode)


def grow_ane_head(yn_last, mode):
    """Draft head inside the MTP program: the commit call already gave the first level's logits (last row); each next
    level is one MTP call over the tree so far, whose new rows' logits give the level after."""
    widths = [1] * int(mode[5:]) if mode.startswith("chain") else [int(w) for w in mode[4:].split("-")]
    nodes, depth, hn = [], [], []
    tops = MA.top([MA.last_row], widths[0])
    lvl_rows = [-1]
    for d, w in enumerate(widths):
        new = []
        for j, par in enumerate(lvl_rows):
            for t in tops[j][:(w if j == 0 else 1)]:
                nodes.append((int(t), par))
                depth.append(d + 1)
                hn.append(yn_last if par < 0 else ys[par])
                new.append(len(nodes) - 1)
        if d == len(widths) - 1:
            break
        t = time.perf_counter()
        ys = MA.tree([tk for tk, _ in nodes], [p for _, p in nodes], np.stack(hn), depth)
        tops = MA.top(new, widths[d + 1])
        T_["mtp"] += time.perf_counter() - t
        lvl_rows = new
    return nodes


def grow_ane_full(yn_last, mode):
    """As grow(), with the MTP layer on the ANE: each level re-runs the whole draft tree so far in one call (rows see
    their ancestors through anc), so no draft KV is kept."""
    widths = [1] * int(mode[5:]) if mode.startswith("chain") else [int(w) for w in mode[4:].split("-")]
    nodes, depth, hn = [], [], []
    lvl_rows, lvl_y = [-1], yn_last[None]
    for d, w in enumerate(widths):
        tops = head_top(lvl_y, w)
        new = []
        for j, par in enumerate(lvl_rows):
            for t in tops[j][:(w if j == 0 else 1)]:
                nodes.append((int(t), par))
                depth.append(d + 1)
                hn.append(yn_last if par < 0 else ys[par])
                new.append(len(nodes) - 1)
        if d == len(widths) - 1:
            break
        t = time.perf_counter()
        ys = MA.tree([tk for tk, _ in nodes], [p for _, p in nodes], np.stack(hn), depth)
        T_["mtp"] += time.perf_counter() - t
        lvl_rows, lvl_y = new, ys[new]
    return nodes


def generate(ids, mode):
    m.reset()
    m.keep_hidden, m.hid = mode != "plain", []
    t = time.perf_counter()
    lg, _ = m.feed(ids)
    m.keep_hidden = False
    out = [int(np.argmax(lg))]
    t_pf = time.perf_counter() - t
    if mode != "plain":
        t = time.perf_counter()
        H = np.concatenate(m.hid)
        MM = MA if BACKEND == "ane" else M
        MM.reset()
        y_all = MM.commit(H, list(ids[1:]) + [out[0]])
        y_last = y_all[-1]
        T_["mtp"] += time.perf_counter() - t
    calls = 0
    t0 = time.perf_counter()
    while len(out) < N_GEN and out[-1] not in EOS:
        draft = [] if mode == "plain" else (grow_ane if BACKEND == "ane" else grow)(y_last, mode)
        nodes = [Node(out[-1], -1)] + [Node(tk, 0 if p < 0 else 1 + p) for tk, p in draft]
        t = time.perf_counter()
        lg, _ = m.run(nodes, 0)
        T_["main"] += time.perf_counter() - t
        calls += 1
        p = int(np.argmax(lg[0]))
        path, right, cur = [0], [], -1
        while True:
            nxt = next((i for i, (tk, par) in enumerate(draft) if par == cur and tk == p), None)
            if nxt is None:
                break
            path.append(1 + nxt)
            right.append(p)
            cur = nxt
            p = int(np.argmax(lg[1 + nxt]))
        right.append(p)
        if mode != "plain":
            Hr = m.hidden(path)
        m.accept_path(path)
        if mode != "plain":
            t = time.perf_counter()
            y_last = MM.commit(Hr, right)[-1]
            T_["mtp"] += time.perf_counter() - t
        out += right
    dec = time.perf_counter() - t0
    out = out[:N_GEN]
    e = next((i for i, tk in enumerate(out) if tk in EOS), None)
    return (out if e is None else out[:e + 1]), t_pf, dec, calls


import prompts as PS  # noqa: E402
NAMES, prompts = PS.get(SRC_MODEL)
generate(prompts[0][:40], "plain")
res = {"build": build, "rec": REC, "backend": BACKEND, "modes": {}}
plain_out = {}
for mode in MODES:
    for k in T_:
        T_[k] = 0.0
    rows, tot_dec, tot_tok, tot_calls = [], 0.0, 0, 0
    w0, gen_tok = PS.now(), 0
    for i, ids in enumerate(prompts):
        best = None
        for _ in range(REP):
            o, pf, dec, calls = generate(ids, mode)
            gen_tok += len(o)
            if best is None or dec < best[2]:
                best = (o, pf, dec, calls)
        o, pf, dec, calls = best
        if mode == "plain":
            plain_out[i] = o
        same = o == plain_out.get(i)
        if not same and i in plain_out:
            a = plain_out[i]
            div = next((k for k in range(min(len(a), len(o))) if a[k] != o[k]), min(len(a), len(o)))
        else:
            div = None
        rows.append({"prompt": NAMES[i], "tokens": len(o), "dec_ms": round(dec * 1000, 1), "calls": calls,
                     "tok_per_call": round((len(o) - 1) / max(calls, 1), 2), "same": same, "diverge_at": div})
        tot_dec += dec
        tot_tok += len(o) - 1
        tot_calls += calls
    PS.mark(mode, w0, PS.now(), gen_tok)
    split = {k: round(v / max(1, REP * tot_calls) * 1000, 2) for k, v in T_.items()}
    res["modes"][mode] = {"tok_s": round(tot_tok / tot_dec, 1), "tok_per_call": round(tot_tok / tot_calls, 2),
                          "same": sum(r["same"] for r in rows), "ms_per_call_split": split, "items": rows}
    print(mode, {k: v for k, v in res["modes"][mode].items() if k != "items"}, flush=True)
    for r in rows:
        print("   ", json.dumps(r, ensure_ascii=False), flush=True)
Path(out_path).write_text(json.dumps(res, indent=1, ensure_ascii=False))
