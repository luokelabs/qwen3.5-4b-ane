"""Puts matrices of a 4-bit export in 8-bit: int8 (round to nearest, one scale per row) for layers in [lo, hi) and,
outside that range, for the matrix names in ALSO (e.g. "down" = every layer's mlp down_proj). Other tensors copied.

    python quant/mixed_int8.py <hf model dir> <4-bit export dir> <out dir> <lo> <hi> [also,...]
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

model, src, out = map(Path, sys.argv[1:4])
lo, hi = int(sys.argv[4]), int(sys.argv[5])
also = set(sys.argv[6].split(",")) if len(sys.argv) > 6 else set()
wmap = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
out.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.safetensors")):
    parts = f.stem.split("_")
    if parts[0] != "layer":
        shutil.copyfile(f, out / f.name)
        continue
    i = int(parts[1])
    with safe_open(f, framework="pt") as t:
        meta, names = t.metadata(), sorted({k.rsplit(".", 1)[0] for k in t.keys()})
        old = {k: t.get_tensor(k) for k in t.keys()}
    pick = names if lo <= i < hi else [k for k in names if k in also]
    if not pick:
        shutil.copyfile(f, out / f.name)
        continue
    new = {k: v for k, v in old.items() if k.rsplit(".", 1)[0] not in pick}
    for k in pick:
        key = f"model.language_model.layers.{i}." + (k if f.stem.endswith("_mixer") else f"mlp.{k}_proj") + ".weight"
        with safe_open(model / wmap[key], framework="pt") as t:
            w = t.get_tensor(key).float()
        s = (w.abs().amax(1).clamp_min(1e-8) / 127).to(torch.float16)
        new[f"{k}.int8"] = torch.round(w / s.float()[:, None]).clamp(-127, 127).to(torch.int8)
        new[f"{k}.scale"] = s
    save_file(new, str(out / f.name), metadata=meta)
