"""MTP weights of Qwen3.5-4B -> work/mtp_fp16.npz (fp16, RMSNorm weights with the +1 already added), plus the main
model's final norm weight (h for MTP = the main model's last hidden after its final norm).

    .venv-mlx/bin/python mtp/export.py models/Qwen3.5-4B work/mtp_fp16.npz
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
want = [k for k in idx if k.startswith("mtp.")] + ["model.language_model.norm.weight"]
w = {}
for f in sorted({idx[k] for k in want}):
    d = mx.load(str(src / f))
    w.update({k: d[k] for k in want if k in d})
o = {}
for k, v in w.items():
    a = np.array(v.astype(mx.float32))
    name = k.replace("mtp.layers.0.", "").replace("mtp.", "").replace("model.language_model.norm.weight", "final_norm")
    if a.ndim == 1:                       # every RMSNorm here is zero-centred (weight + 1)
        a = a + 1.0
    o[name] = a.astype(np.float16)
    print(name, a.shape)
np.savez(out, **o)
