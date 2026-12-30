"""Core AI build of Qwen3.5-4B's MTP layer for the Neural Engine: fc + one gated full-attention decoder layer + the
MTP norm, tree entries t<T> (rows see their ancestors through `anc`, like export/tree_build.py). The vocabulary head is
not in here: the runtime feeds the output to the tree build's own head (mtp/mtp_ane.py).

    $CONV export/mtp_build.py <work/mtp_fp16.npz> <out dir> [Ts=2,8,12]

Inputs  e (1, hid, 1, T) token embeddings   hn (1, hid, 1, T) the hidden each row continues from (a main-model row
        multiplied by the main final-norm weight, or the parent's yn)   cos / sin (T, rot)   mask (1, KV) history
        anc (T, T) ancestor-or-self   k / v (nkv, KV, hd) MTP history
Outputs yn (1, hid, 1, T) = mtp.norm(y)   k_new / v_new (nkv, T, hd)
Weights: int8 per output channel (fc, q / k / v / o, gate / up / down), norms fp16. Uses Forge's AttnW / LayerW with
layer index 3 (a full-attention layer of the config), no rotations.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree_build as TB  # noqa: E402  (Forge setup, numerics patches, KV)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

QB = TB.QB
I = 3                                   # a full-attention layer index of the config (only the layer type is read)
hid, nkv, hd, rot, KV = QB.hid, QB.nkv, QB.hd, QB.rot, TB.KV


def int8_rows(w):
    w = w.astype(np.float32)
    s = np.abs(w).max(1) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8), s.astype(np.float16)


class MTPEntry(nn.Module):
    def __init__(self, layer, fc, nE, nH, nO, T, heads=()):
        super().__init__()
        self.layer, self.fc, self.T = layer, fc, T
        self.heads = nn.ModuleList(heads)        # draft vocabulary head parts (env MTP_VOCAB), logits l0, l1, ...
        self.register_buffer("nE", nE)
        self.register_buffer("nH", nH)
        self.register_buffer("nO", nO)

    names_in = ["e", "hn", "cos", "sin", "mask", "anc", "k", "v"]

    @property
    def names_out(self):
        return ["yn", "k_new", "v_new"] + [f"l{i}" for i in range(len(self.heads))]

    def forward(self, e, hn, cos, sin, mask, anc, k, v):
        x = self.fc(torch.cat([QB.rms_hidden(e, self.nE), QB.rms_hidden(hn, self.nH)], 1))
        tri0 = QB.tri
        QB.tri = lambda n, strict: (anc - torch.eye(n, dtype=anc.dtype)) if strict else anc
        try:
            h = QB.rms_hidden(x, self.layer.ln1)
            y, kt, vt = self.layer.mix(h, cos, sin, mask, k, v, KV, self.T, None, False, None, False)
            x = self.layer.mlp(x + y)
        finally:
            QB.tri = tri0
        yn = QB.rms_hidden(x, self.nO)
        return (yn, kt, vt, *[h(yn) for h in self.heads])

    def example(self):
        T, f = self.T, torch.float16
        return (torch.randn(1, hid, 1, T, dtype=f) * 0.02, torch.randn(1, hid, 1, T, dtype=f), torch.ones(T, rot, dtype=f),
                torch.zeros(T, rot, dtype=f), torch.zeros(1, KV, dtype=f), torch.tril(torch.ones(T, T, dtype=f)),
                torch.zeros(nkv, KV, hd, dtype=f), torch.zeros(nkv, KV, hd, dtype=f))


def main():
    z = np.load(sys.argv[1])
    out = Path(sys.argv[2])
    Ts = [int(t) for t in (sys.argv[3] if len(sys.argv) > 3 else "2,8,12").split(",")]
    out.mkdir(parents=True, exist_ok=True)
    W = {}
    for n in ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"):
        W[f"{I}/{n}"] = z[n].astype(np.float32) - 1.0          # Forge adds the 1 back (zero-centred norms)
    for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
              "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        W[f"{I}/{n}.weight/int8"], W[f"{I}/{n}.weight/scale"] = int8_rows(z[n + ".weight"])
    QB.KNOWN_LUTS.clear()
    layer = QB.LayerW(W, I).eval().to(torch.float16)
    Wf = {}
    Wf["fc/int8"], Wf["fc/scale"] = int8_rows(z["fc.weight"])
    fc = QB.QConv(Wf, "fc").eval().to(torch.float16)
    heads = []
    voc = os.environ.get("MTP_VOCAB")
    if voc:                                  # tied embedding rows of the draft vocabulary, int8, parts of 32768
        ids = np.load(voc)
        emb = np.load(os.environ["EMBED_NPY"], mmap_mode="r")
        for a in range(0, len(ids), 32768):
            Wh = {}
            Wh["h/int8"], Wh["h/scale"] = int8_rows(np.asarray(emb[np.sort(ids[a:a + 32768])], np.float32))
            heads.append(QB.QConv(Wh, "h").eval().to(torch.float16))
    v = lambda k: torch.from_numpy(z[k].astype(np.float16)).view(1, -1, 1, 1)  # noqa: E731  (+1 already in the npz)
    es = [MTPEntry(layer, fc, v("pre_fc_norm_embedding.weight"), v("pre_fc_norm_hidden.weight"), v("norm.weight"), T, heads)
          .eval().to(torch.float16) for T in Ts]
    t0 = time.time()
    QB.save_program([(f"t{T}", e, MTPEntry.names_in, e.names_out) for T, e in zip(Ts, es)], out / "mtp.aimodel")
    vocab = [int(x) for a in range(0, len(ids), 32768) for x in np.sort(ids[a:a + 32768])] if voc else None
    (out / "manifest.json").write_text(json.dumps({"Ts": Ts, "KV": KV, "file": "mtp.aimodel", "layer_index": I,
                                                   "weights": "int8 per output channel", "head_parts": len(heads),
                                                   "vocab": vocab}))
    print(json.dumps({"saved": str(out / "mtp.aimodel"), "secs": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
