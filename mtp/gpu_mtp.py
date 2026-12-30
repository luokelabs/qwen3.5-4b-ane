"""MTP drafts on the GPU (MLX): main model = MLX 4-bit, MTP layer bf16 (work/mtp_fp16.npz), head = the tied 4-bit
embedding. Chains only (DeltaNet state has no tree form here): one main call on [newest ; D drafts]; on a miss the
state is restored and the accepted prefix is fed again (a second call).

    $MLX mtp/gpu_mtp.py <mlx model dir> <out.json>        env MODES (plain,chain1,chain2,chain3), N_GEN, REP, PSET
"""
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.models.qwen3_5 import DecoderLayer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "mtp"))
from greedy_cmp import eos_ids  # noqa: E402
from paths import SRC_MODEL  # noqa: E402
import prompts as PS  # noqa: E402

src, outp = sys.argv[1], Path(sys.argv[2])
MODES = os.environ.get("MODES", "plain,chain1,chain2,chain3").split(",")
N_GEN, REP = int(os.environ.get("N_GEN", "128")), int(os.environ.get("REP", "2"))
EOS = set(eos_ids(SRC_MODEL))
model, _ = load(src)
lm = model.language_model if hasattr(model, "language_model") else model
tm, args = lm.model, lm.args
z = np.load(os.environ.get("MTP_NPZ", ROOT / "work/mtp_fp16.npz"))
EPS = args.rms_norm_eps
layer = DecoderLayer(args, args.full_attention_interval - 1)
skip = {"fc.weight", "norm.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "final_norm"}
layer.load_weights([(k, mx.array(z[k]).astype(mx.bfloat16)) for k in z.files if k not in skip])
fcW = mx.array(z["fc.weight"]).astype(mx.bfloat16)
nE, nH, nO = (mx.array(z[k]).astype(mx.bfloat16) for k in ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "norm.weight"))
mx.eval(layer.parameters(), fcW, nE, nH, nO)
head = tm.embed_tokens.as_linear
ST = {}


def mtp_run(toks, hn):
    e = tm.embed_tokens(mx.array(toks)[None])
    x = mx.concatenate([mx.fast.rms_norm(e, nE, EPS), mx.fast.rms_norm(hn, nH, EPS)], -1) @ fcW.T
    y = layer(x, create_attention_mask(x, ST["mc"]), ST["mc"])
    return mx.fast.rms_norm(y, nO, EPS)


def snap(cs):
    return [list(c.cache) if hasattr(c, "cache") else c.offset for c in cs]


def put(cs, s):
    for c, v in zip(cs, s):
        if hasattr(c, "cache"):
            c.cache = list(v)
        else:
            c.offset = v


def generate(ids, D):
    C = make_prompt_cache(model)
    ST["mc"] = KVCache()
    hs = []
    for a in range(0, len(ids), 512):
        h = tm(mx.array(ids[a:a + 512])[None], cache=C)
        mx.eval(h)
        hs.append(h)
    H = mx.concatenate(hs, 1)
    out = [int(mx.argmax(head(H[:, -1])).item())]
    if D:
        y_last = mtp_run(list(ids[1:]) + [out[0]], H)[:, -1:]
    calls = 0
    t0 = time.perf_counter()
    while len(out) < N_GEN and out[-1] not in EOS:
        draft = []
        if D:
            off = ST["mc"].offset
            y = y_last
            draft.append(int(mx.argmax(head(y)).item()))
            for _ in range(D - 1):
                y = mtp_run([draft[-1]], y)
                draft.append(int(mx.argmax(head(y)).item()))
            ST["mc"].trim(ST["mc"].offset - off)
        saved = snap(C) if draft else None
        h = tm(mx.array([out[-1]] + draft)[None], cache=C)
        preds = mx.argmax(head(h), -1)[0].tolist()
        calls += 1
        n = 0
        while n < len(draft) and preds[n] == draft[n]:
            n += 1
        right = draft[:n] + [preds[n]]
        if n < len(draft):
            put(C, saved)
            h = tm(mx.array([out[-1]] + draft[:n])[None], cache=C)
            mx.eval(h)
            calls += 1
        if D:
            y_last = mtp_run(right, h[:, :n + 1])[:, -1:]
            mx.eval(y_last)
        out += right
    dec = time.perf_counter() - t0
    out = out[:N_GEN]
    e = next((i for i, t in enumerate(out) if t in EOS), None)
    return (out if e is None else out[:e + 1]), dec, calls


NAMES, prompts = PS.get(SRC_MODEL)
generate(prompts[0][:40], 2)
res = {"model": src, "modes": {}}
plain = {}
for mode in MODES:
    D = 0 if mode == "plain" else int(mode[5:])
    rows, td, tt, tc = [], 0.0, 0, 0
    w0, gen_tok = PS.now(), 0
    for i, ids in enumerate(prompts):
        best = None
        for _ in range(REP):
            r = generate(ids, D)
            gen_tok += len(r[0])
            if best is None or r[1] < best[1]:
                best = r
        o, dec, calls = best
        if mode == "plain":
            plain[i] = o
        rows.append({"prompt": NAMES[i], "tokens": len(o), "dec_ms": round(dec * 1000, 1), "calls": calls, "same": o == plain.get(i), "out": o})
        td += dec
        tt += len(o) - 1
        tc += calls
    PS.mark("gpu_" + mode, w0, PS.now(), gen_tok)
    if os.environ.get("MARGIN") and mode != "plain":   # plain model's top1-top2 logit gap where this mode diverges
        for i, r in enumerate(rows):
            a, b = plain[i], r["out"]
            k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None)
            if k is not None:
                lg = head(tm(mx.array(list(prompts[i]) + a[:k])[None]))[0, -1].astype(mx.float32)
                top = mx.sort(lg)[-2:].tolist()
                r["diverge_at"], r["plain_margin"] = k, round(top[1] - top[0], 3)
    res["modes"][mode] = {"tok_s": round(tt / td, 1), "main_calls_per_token": round(tc / tt, 2),
                          "same": sum(r["same"] for r in rows), "items": rows}
    print(mode, {k: v for k, v in res["modes"][mode].items() if k != "items"}, flush=True)
    for r in rows:
        print("   ", {k: v for k, v in r.items() if k != "out"}, flush=True)
outp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
