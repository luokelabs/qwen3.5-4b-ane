"""J/token from bench.py results (POWER=1): whole machine (PSTR) and net of idle, per phase and length.
    python eval/power_table.py <bench.json> ..."""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    r = json.load(open(f))
    p, idle = r["power"], r["power"]["idle_w"]
    print(f"{f}: idle {idle:.1f} W")
    for L, v in r["lens"].items():
        for ph, rate in (("prefill", v["prefill_tok_s"]), ("decode", v["decode_tok_s"])):
            ws = [x["w"] for k, x in p.items() if k.startswith(f"{ph}_{L}_") and x["w"]]
            w = float(np.median(ws))
            print(f"  {ph:7s} {L:>5}: {rate:7.1f} tok/s  {w:5.1f} W  {w / rate:.3f} J/tok  net {(w - idle) / rate:.3f} J/tok")
