"""How often would Qwen3.5-4B's own MTP head guess the next-next token right on our 12 chats? (MLX, bf16, any Mac.)

    .venv-mlx/bin/python eval/mtp_accept.py models/Qwen3.5-4B results/mtp_accept.json

Sequence = chat prompt + the bf16 greedy reply (results/gen_bf16.json), teacher forced in one pass.
MTP (as Qwen3-Next / vLLM): x = fc([pre_fc_norm_embedding(embed(t[i+1])) ; pre_fc_norm_hidden(h[i])]), one full
attention decoder layer over the sequence, mtp.norm, the tied head -> predicts t[i+2].
Depth 2 / 3: the same layer again on its own output (pre-norm) with the next token's embedding.
Both h = the main model's last hidden before and after the final norm are tried (which one Qwen trained on is not
written in the config). Counts only positions inside the reply.
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.qwen3_5 import DecoderLayer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from greedy_cmp import chat_ids  # noqa: E402

src, outp = Path(sys.argv[1]), Path(sys.argv[2])
model, _ = load(str(src))
lm = model.language_model
tm = lm.model
args = lm.args
H = args.hidden_size

# MTP weights
idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
w = {}
for f in sorted({v for k, v in idx.items() if k.startswith("mtp.")}):
    w.update({k: v for k, v in mx.load(str(src / f)).items() if k.startswith("mtp.")})
layer = DecoderLayer(args, args.full_attention_interval - 1)
lw = {k[len("mtp.layers.0."):]: v for k, v in w.items() if k.startswith("mtp.layers.0.")}
for k in list(lw):
    if k.endswith(("layernorm.weight", "q_norm.weight", "k_norm.weight")):
        lw[k] = lw[k] + 1.0
layer.load_weights(list(lw.items()))
fc = nn.Linear(2 * H, H, bias=False)
fc.load_weights([("weight", w["mtp.fc.weight"])])
nE, nH, nO = (nn.RMSNorm(H, eps=args.rms_norm_eps) for _ in range(3))
nE.load_weights([("weight", w["mtp.pre_fc_norm_embedding.weight"] + 1.0)])
nH.load_weights([("weight", w["mtp.pre_fc_norm_hidden.weight"] + 1.0)])
nO.load_weights([("weight", w["mtp.norm.weight"] + 1.0)])
mx.eval(layer.parameters(), fc.parameters())


def head(x):
    return tm.embed_tokens.as_linear(x) if args.tie_word_embeddings else lm.lm_head(x)


def mtp(emb_next, h):
    x = fc(mx.concatenate([nE(emb_next), nH(h)], axis=-1))
    mask = "causal"
    y = layer(x, mask=mask, cache=None)
    return y, head(nO(y))


gen = json.loads((ROOT / "results/gen_bf16.json").read_text())
prompts = chat_ids(src)[1]
final_norm = tm.norm
res = {}
for which in ("post_norm",):
    hit = {1: 0, 2: 0, 3: 0}
    chain = {1: 0, 2: 0, 3: 0}
    tot = 0
    topk = {2: 0, 3: 0}
    for ids, g in zip(prompts, gen):
        seq = list(ids) + list(g["tokens"])
        S = mx.array(seq)[None]
        tm.norm = lambda x: x                      # noqa: E731  last hidden before the final norm
        hpre = tm(S)
        tm.norm = final_norm
        h = hpre if which == "pre_norm" else final_norm(hpre)
        main_pred = mx.argmax(head(final_norm(hpre)), -1)[0]   # t[i+1] predictions of the main model
        emb = tm.embed_tokens(S)
        n = len(seq)
        P = len(ids)
        # depth d predicts t[i+1+d] from h[i] and tokens t[i+1..i+d]
        hs, preds = h, []
        for d in (1, 2, 3):
            e_next = mx.concatenate([emb[:, d:], mx.zeros((1, d, H), emb.dtype)], axis=1)
            y, lg = mtp(e_next, hs)
            preds.append(mx.argmax(lg, -1)[0])
            if d == 1:
                top3 = mx.argsort(-lg, axis=-1)[0, :, :3]
            hs = y
        mx.eval(preds, main_pred, top3)
        t3 = top3.tolist()
        pr = [p.tolist() for p in preds]
        for i in range(P - 1, n - 4):              # main model at i produces t[i+1] (a reply token)
            tot += 1
            topk[2] += seq[i + 2] in t3[i][:2]
            topk[3] += seq[i + 2] in t3[i][:3]
            ok = True
            for d in (1, 2, 3):
                good = pr[d - 1][i] == seq[i + 1 + d]
                hit[d] += good
                ok = ok and good
                chain[d] += ok
    res[which] = {"positions": tot, "hit_at_depth": {d: round(hit[d] / tot, 3) for d in hit},
                  "chain_accept": {d: round(chain[d] / tot, 3) for d in chain},
                  "depth1_in_top2": round(topk[2] / tot, 3), "depth1_in_top3": round(topk[3] / tot, 3), "expected_tokens_per_call_d3": round(1 + sum(chain[d] / tot for d in chain), 2)}
    print(which, res[which], flush=True)
outp.write_text(json.dumps(res, indent=1))
