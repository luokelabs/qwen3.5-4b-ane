"""GPTQ of the tied LM head alone, after the layers were quantized (the full qwen38_gptq_27b.py run can run out of
memory at the head step on a 36 GB Mac). Same calibration rows (32 WikiText + 32 Chinese), same format and AW / ASYM
settings, through Forge's own quantize_linear.

    step 1 (MLX env):   python quant/head_gptq.py feats <hf model dir> <layer export dir> <feats dir>
    step 2 (GPTQ env):  python quant/head_gptq.py gptq  <hf model dir> <feats dir> <out lm_head.safetensors>

feats: final-norm hidden states of the calibration rows on the bf16 model (fp.npy) and with the exported layers
(q.npy), fp16, (rows * 1024, hidden). gptq: quantize_linear(head, q rows, "LUT4 per-tensor + pcs", fp rows).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NW, NZ, NC, SEQ = int(os.environ.get("NW", "32")), int(os.environ.get("NZ", "32")), int(os.environ.get("NC", "0")), 1024


def cal_rows():
    d = ROOT / "work/data"
    w = np.load(d / "qwen38_train_ids.npy")[: NW * SEQ].reshape(NW, SEQ)
    z = np.load(d / "zh_cal_rows.npy")[:NZ]
    parts = [w, z] + ([np.load(d / "chat_cal_rows.npy")[:NC]] if NC else [])
    return np.concatenate(parts).astype(np.int64)


def feats(src, exp, out):
    import mlx.core as mx
    from mlx_lm import load
    from safetensors.numpy import load_file
    sys.path.insert(0, str(ROOT / "eval"))
    out.mkdir(parents=True, exist_ok=True)
    model, _ = load(src)
    inner = model.language_model.model
    rows = cal_rows()

    def run(name):
        f = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=np.float16,
                                      shape=(len(rows) * SEQ, inner.norm.weight.shape[0]))
        for i, r in enumerate(rows):
            h = inner(mx.array(r)[None])[0].astype(mx.float16)
            f[i * SEQ:(i + 1) * SEQ] = np.array(h)
        f.flush()
        print(name, f.shape, flush=True)
    run("fp")
    from fq_eval_deq import deq                                  # noqa: E402
    P = "language_model.model.layers.{}.{}.weight"
    for fn in sorted(exp.glob("layer_*.safetensors")):
        i, mixer = int(fn.stem.split("_")[1]), fn.stem.endswith("_mixer")
        t = load_file(str(fn))
        keys = sorted({k.rsplit(".", 1)[0] for k in t})
        model.load_weights([(P.format(i, k if mixer else f"mlp.{k}_proj"), mx.array(deq(t, k)).astype(mx.bfloat16))
                            for k in keys], strict=False)
        mx.eval(model.parameters())
    run("q")


def gptq_head(src, fdir, out):
    os.environ.setdefault("MODEL", str(src))
    os.environ.setdefault("HEAD", "LUT4 per-tensor + pcs")
    os.environ.setdefault("FORMAT", "LUT4 per-tensor + pcs")
    os.environ.setdefault("METHOD", "gptq")
    os.environ.setdefault("AW", "1")
    os.environ.setdefault("ASYM", "1")
    sys.path.insert(0, str(ROOT / "third_party/anemll-forge/scripts"))
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import qwen38_gptq_27b as G
    name = "model.language_model.embed_tokens.weight"
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(src / wmap[name]), framework="pt") as t:
        w = t.get_tensor(name)
    head = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
    head.weight.data = w.to(torch.bfloat16)
    q, f = np.load(fdir / "q.npy", mmap_mode="r"), np.load(fdir / "fp.npy", mmap_mode="r")
    B = 8 * SEQ
    xs = [torch.from_numpy(np.array(q[a:a + B])).to(G.DEVICE) for a in range(0, len(q), B)]
    xf = [torch.from_numpy(np.array(f[a:a + B])).to(G.DEVICE) for a in range(0, len(f), B)]
    qq, e, snr_db, _ = G.quantize_linear(head, xs, G.HEAD, xf, 0, ("lm_head.safetensors", "lm_head"))
    save_file(G.pack("lm_head", e, qq), str(out), metadata={"format": G.HEAD})
    print(f"lm_head {G.HEAD}: held-out logit SNR {snr_db:.2f} dB -> {out}", flush=True)


if __name__ == "__main__":
    cmd, src = sys.argv[1], Path(sys.argv[2])
    if cmd == "feats":
        feats(str(src), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        gptq_head(src, Path(sys.argv[3]), Path(sys.argv[4]))
