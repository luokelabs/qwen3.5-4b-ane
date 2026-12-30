"""Greedy decoding on the ANE build vs MLX on the GPU, chat prompts with thinking off.

    python eval/greedy_cmp.py gen ane <build dir> <out.json> [n_new]
    python eval/greedy_cmp.py gen mlx <model dir> <out.json> [n_new] [bits]     (bits: quantize on load, group 64)
    python eval/greedy_cmp.py tf  ane <build dir> <ref gen.json> <out.json>    (teacher-forced on the ref's tokens)
    python eval/greedy_cmp.py tf  mlx <model dir> <ref gen.json> <out.json>
    python eval/greedy_cmp.py cmp <ref.json> <other.json>

gen: greedy tokens per prompt. tf: the ANE's argmax at every position of the reference continuation (top-1 agreement
along the reference path, no drift). cmp: identical-prefix length and token agreement of two gen files.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROMPTS = [
    "用三句话介绍一下苹果的神经网络引擎。",
    "请写一封简短的邮件，告诉同事明天上午十点的会议改到下午三点。",
    "把下面这句话翻译成英文：今天的天气很好，我们去公园散步吧。",
    "解释一下为什么天空是蓝色的，给小学生听。",
    "列出五个提高睡眠质量的建议。",
    "Explain in a short paragraph why the sky is blue.",
    "Write a haiku about winter mornings.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Write a SQL query that returns the ten customers with the highest total order amount.",
    "What is 17 * 23? Show the steps.",
    "Give me a JSON object describing a book with title, author, year and tags.",
]


sys.path.insert(0, str(Path(__file__).parent))


def chat_ids(tok_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    out = []
    for p in PROMPTS:
        s = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
        out.append(tok.encode(s, add_special_tokens=False))
    return tok, out


def eos_ids(tok_dir):
    c = json.loads((Path(tok_dir) / "config.json").read_text())
    e = c.get("text_config", c).get("eos_token_id", c.get("eos_token_id"))
    e = e if isinstance(e, list) else [e]
    return set(e) | {248046, 248044}           # <|im_end|>, <|endoftext|>


def gen_ane(build, n_new):
    from paths import SRC_MODEL
    from tree_ane import Node, TreeModel
    tok, prompts = chat_ids(SRC_MODEL)
    eos = eos_ids(SRC_MODEL)
    m = TreeModel(build)
    res = []
    for p, ids in zip(PROMPTS, prompts):
        m.reset()
        t0 = time.perf_counter()
        lg, _ = m.feed(ids)
        t1 = time.perf_counter()
        out = []
        t = int(np.argmax(lg))
        while len(out) < n_new:
            out.append(t)
            if t in eos:
                break
            lg, _ = m.run([Node(t, -1)], 1)
            t = int(np.argmax(np.asarray(lg[0], np.float32)))
        t2 = time.perf_counter()
        res.append({"prompt": p, "n_prompt": len(ids), "tokens": out, "text": tok.decode(out),
                    "prefill_s": t1 - t0, "decode_tok_s": (len(out) - 1) / (t2 - t1) if len(out) > 1 else None})
        print(json.dumps({"p": p[:20], "n": len(out), "dec": res[-1]["decode_tok_s"]}, ensure_ascii=False), flush=True)
    return res


def gen_mlx(path, n_new, bits=None):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    model = load(path)[0]
    if bits:
        nn.quantize(model, group_size=64, bits=bits)
        mx.eval(model.parameters())
    tok, prompts = chat_ids(path)
    eos = eos_ids(path)
    res = []
    for p, ids in zip(PROMPTS, prompts):
        c = make_prompt_cache(model)
        t0 = time.perf_counter()
        lg = model(mx.array(ids)[None], cache=c)[0, -1]
        t = int(mx.argmax(lg).item())
        t1 = time.perf_counter()
        out = []
        while len(out) < n_new:
            out.append(t)
            if t in eos:
                break
            lg = model(mx.array([[t]]), cache=c)[0, -1]
            t = int(mx.argmax(lg).item())
        t2 = time.perf_counter()
        res.append({"prompt": p, "n_prompt": len(ids), "tokens": out, "text": tok.decode(out),
                    "prefill_s": t1 - t0, "decode_tok_s": (len(out) - 1) / (t2 - t1) if len(out) > 1 else None})
        print(json.dumps({"p": p[:20], "n": len(out), "dec": res[-1]["decode_tok_s"]}, ensure_ascii=False), flush=True)
    return res


def tf_ane(build, ref):
    """Feed prompt + reference continuation in chains of 8; ANE argmax at each position vs the next ref token."""
    from paths import SRC_MODEL
    from tree_ane import Node, TreeModel
    _, prompts = chat_ids(SRC_MODEL)
    m = TreeModel(build)
    res = []
    for ids, r in zip(prompts, ref):
        m.reset()
        lg, _ = m.feed(ids)
        preds = [int(np.argmax(lg))]
        toks = r["tokens"]
        for a in range(0, len(toks) - 1, 8):
            blk = toks[a:min(a + 8, len(toks) - 1)]
            z, _ = m.run([Node(t, i - 1) for i, t in enumerate(blk)], 0, 8)
            preds += [int(np.argmax(np.asarray(z[i], np.float32))) for i in range(len(blk))]
            m.accept(len(blk))
        agree = [int(p == t) for p, t in zip(preds, toks)]
        res.append({"prompt": r["prompt"], "n": len(toks), "agree": sum(agree), "first_miss": agree.index(0) if 0 in agree else None})
        print(json.dumps(res[-1], ensure_ascii=False), flush=True)
    tot = sum(x["n"] for x in res)
    return {"per_prompt": res, "top1_agree": sum(x["agree"] for x in res) / tot, "tokens": tot}


def tf_mlx(path, ref):
    """Same as tf_ane with an MLX model: one forward over prompt + reference continuation."""
    import mlx.core as mx
    from mlx_lm import load
    model = load(path)[0]
    head = None
    exp = os.environ.get("FQ_EXPORT")  # fake-quant: swap in the dequantized matrices of a forge export (FQ_PARTS)
    if exp:
        from fq_eval_deq import deq
        from safetensors.numpy import load_file
        parts = os.environ.get("FQ_PARTS", "mlp,mixer,head").split(",")
        P = "language_model.model.layers.{}.{}.weight"
        for f in sorted(Path(exp).glob("layer_*.safetensors")):
            i, mixer = int(f.stem.split("_")[1]), f.stem.endswith("_mixer")
            if ("mixer" if mixer else "mlp") not in parts:
                continue
            t = load_file(str(f))
            keys = sorted({k.rsplit(".", 1)[0] for k in t})
            model.load_weights([(P.format(i, k if mixer else f"mlp.{k}_proj"), mx.array(deq(t, k)).astype(mx.bfloat16))
                                for k in keys], strict=False)
            mx.eval(model.parameters())
        if "head" in parts:
            head = mx.array(deq(load_file(str(Path(exp) / "lm_head.safetensors")), "lm_head")).astype(mx.bfloat16)
    _, prompts = chat_ids(path)
    res = []
    for ids, r in zip(prompts, ref):
        toks = r["tokens"]
        x = mx.array(ids + toks[:-1])[None]
        z = (model(x) if head is None else model.language_model.model(x) @ head.T)[0, len(ids) - 1:]
        preds = np.array(mx.argmax(z, -1)).tolist()
        agree = [int(p == t) for p, t in zip(preds, toks)]
        res.append({"prompt": r["prompt"], "n": len(toks), "agree": sum(agree), "first_miss": agree.index(0) if 0 in agree else None})
    tot = sum(x["n"] for x in res)
    return {"per_prompt": res, "top1_agree": sum(x["agree"] for x in res) / tot, "tokens": tot}


def cmp(a, b):
    rows, same, tot, full = [], 0, 0, 0
    for x, y in zip(a, b):
        n = min(len(x["tokens"]), len(y["tokens"]))
        pre = next((i for i in range(n) if x["tokens"][i] != y["tokens"][i]), n)
        rows.append({"prompt": x["prompt"][:24], "len_ref": len(x["tokens"]), "same_prefix": pre,
                     "identical": x["tokens"] == y["tokens"]})
        same += pre
        tot += len(x["tokens"])
        full += x["tokens"] == y["tokens"]
    return {"rows": rows, "identical_prompts": f"{full}/{len(rows)}", "prefix_tokens_frac": same / tot}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        kind, path, out = sys.argv[2:5]
        n_new = int(sys.argv[5]) if len(sys.argv) > 5 else 128
        res = gen_ane(path, n_new) if kind == "ane" else gen_mlx(path, n_new, int(sys.argv[6]) if len(sys.argv) > 6 else None)
        Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    elif cmd == "tf":
        ref = json.loads(Path(sys.argv[4]).read_text())
        res = tf_ane(sys.argv[3], ref) if sys.argv[2] == "ane" else tf_mlx(sys.argv[3], ref)
        Path(sys.argv[5]).write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print("top1_agree", res["top1_agree"])
    elif cmd == "cmp":
        print(json.dumps(cmp(json.loads(Path(sys.argv[2]).read_text()), json.loads(Path(sys.argv[3]).read_text())),
                         ensure_ascii=False, indent=1))
