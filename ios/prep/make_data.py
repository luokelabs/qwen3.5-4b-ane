# Phone test data: 12 chat prompts (chat template, thinking off) + bf16 greedy continuations (results/gen_bf16.json),
# and WikiText bench prompts cut like eval/bench.py (rows r*2048 .. +L); optional long.json: the 4 long prompts of mtp/prompts.py.
#   python ios/prep/make_data.py ios/Models/q4b.json [ios/Models/long.json]
# needs results/gen_bf16.json (eval/greedy_cmp.py gen) and work/ref_en/trace.npz (eval/quality.py ref)
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]   # the repository root
sys.path.insert(0, str(R / "eval")); sys.path.insert(0, str(R))
from greedy_cmp import chat_ids, eos_ids
from paths import SRC_MODEL
tok, prompts = chat_ids(SRC_MODEL)
ref = json.load(open(R / "results/gen_bf16.json"))
assert [len(p) for p in prompts] == [r["n_prompt"] for r in ref]
ids = np.load(R / "work/ref_en/trace.npz")["ids"].astype(np.int64).reshape(-1)
bench = {str(L): [ids[r * 2048: r * 2048 + L].tolist() for r in range(3)] for L in (512, 1900)}
out = {"chat": [{"prompt": r["prompt"], "ids": p, "ref": r["tokens"]} for p, r in zip(prompts, ref)],
       "eos": sorted(eos_ids(SRC_MODEL)), "bench": bench}
json.dump(out, open(sys.argv[1], "w"))
print({k: len(v) for k, v in out.items()}, sum(len(r["ref"]) for r in out["chat"]))
if len(sys.argv) > 2:
    import os
    os.environ["PSET"] = "long"
    sys.path.insert(0, str(R / "mtp"))
    import prompts as PS
    names, ids_l = PS.get(SRC_MODEL)
    json.dump([{"prompt": n, "ids": i, "ref": []} for n, i in zip(names, ids_l)], open(sys.argv[2], "w"))
