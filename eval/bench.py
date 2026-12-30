"""Decode / prefill speed, memory and whole-machine power: ANE tree build vs MLX on the GPU, same token rows.

    python eval/bench.py ane <build dir>            <out.json>
    python eval/bench.py mlx <model dir> [bits]     <out.json>      (bits: quantize on load, affine, group 64)

Prompt lengths LENS (env, default 512,1900) are cut from WikiText-2 test rows (work/ref_en/trace.npz). For each length:
prefill the prompt (ANE: p64 blocks + head; MLX: prefill_step 512), then N_DEC (default 128) greedy single-token steps.
Memory: whole-machine wired + this process's phys_footprint, sampled every 100 ms from before the model load.
Power: env POWER=1 runs eval/power/rail_log.py (SMC PSTR = whole machine, 0.5 s) beside the run; IDLE_S of idle first.
"""
import ctypes
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LENS = [int(x) for x in os.environ.get("LENS", "512,1900").split(",")]
N_DEC = int(os.environ.get("N_DEC", "128"))
REPS = int(os.environ.get("REPS", "3"))
IDLE_S = float(os.environ.get("IDLE_S", "20"))


class RusageInfo(ctypes.Structure):          # rusage_info_v2, enough for ri_phys_footprint
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
        "diskio_byteswritten")]


_libc = ctypes.CDLL(None)


def footprint():
    ri = RusageInfo()
    _libc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(ri))
    return ri.phys_footprint


def wired():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    ps = int(out.split("page size of ")[1].split()[0])
    w = next(l for l in out.splitlines() if l.startswith("Pages wired down"))
    return int(w.split()[-1].rstrip(".")) * ps


class MemSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.w0, self.stop, self.peak_fp, self.peak_w = wired(), False, 0, 0

    def run(self):
        while not self.stop:
            self.peak_fp = max(self.peak_fp, footprint())
            self.peak_w = max(self.peak_w, wired())
            time.sleep(0.1)


def rows():
    t = np.load(ROOT / "work/ref_en/trace.npz")
    return t["ids"].astype(np.int64)


def main():
    kind = sys.argv[1]
    out = Path(sys.argv[-1])
    ids = rows()
    plog = None
    marks = []
    if os.environ.get("POWER") == "1":
        plog = out.with_suffix(".power.jsonl")
        plog.unlink(missing_ok=True)
        rp = subprocess.Popen([sys.executable, str(ROOT / "eval/power/rail_log.py"), str(plog)])
        time.sleep(1)
        marks.append(("idle", time.time()))
        time.sleep(IDLE_S)
        marks.append(("idle_end", time.time()))
    mem = MemSampler()
    mem.start()
    t0 = time.time()
    if kind == "ane":
        from tree_ane import Node, TreeModel
        m = TreeModel(sys.argv[2])

        def prefill(p):
            m.reset()
            return int(np.argmax(m.feed(list(p))[0]))

        def step(t):
            return int(np.argmax(np.asarray(m.run([Node(t, -1)], 1)[0][0], np.float32)))
    else:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        model = load(sys.argv[2])[0]
        bits = int(sys.argv[3]) if len(sys.argv) > 4 else None
        if bits:
            nn.quantize(model, group_size=64, bits=bits)
        mx.eval(model.parameters())
        st = {}

        def prefill(p):
            st["c"] = c = make_prompt_cache(model)
            p = mx.array(p)
            for a in range(0, len(p) - 1, 512):        # prefill_step 512 (mlx-vlm-prefill-step-512)
                model(p[a:min(a + 512, len(p) - 1)][None], cache=c)
                mx.eval([x.state for x in c])
            return int(mx.argmax(model(p[-1:][None], cache=c)[0, -1]).item())

        def step(t):
            return int(mx.argmax(model(mx.array([[t]]), cache=st["c"])[0, -1]).item())
    load_s = time.time() - t0
    # warm-up: one short prompt, a few steps
    t = prefill(ids[:64])
    for _ in range(8):
        t = step(t)
    res = {"kind": kind, "model": sys.argv[2], "load_s": load_s, "lens": {}}
    for L in LENS:
        pf, dec = [], []
        for r in range(REPS):
            p = ids[r * 2048: r * 2048 + L]
            marks.append((f"prefill_{L}_{r}", time.time()))
            a = time.perf_counter()
            t = prefill(p)
            pf.append(L / (time.perf_counter() - a))
            marks.append((f"decode_{L}_{r}", time.time()))
            a = time.perf_counter()
            for _ in range(N_DEC):
                t = step(t)
            dec.append(N_DEC / (time.perf_counter() - a))
            marks.append((f"end_{L}_{r}", time.time()))
        res["lens"][L] = {"prefill_tok_s": statistics.median(pf), "decode_tok_s": statistics.median(dec),
                          "prefill_all": pf, "decode_all": dec}
        print(json.dumps({L: res["lens"][L]}), flush=True)
    mem.stop = True
    mem.join()
    res["peak_footprint_gb"] = mem.peak_fp / 2**30
    res["peak_wired_delta_gb"] = (mem.peak_w - mem.w0) / 2**30
    res["marks"] = marks
    if plog:
        time.sleep(1)
        rp.terminate()
        res["power"] = power_summary(plog, marks)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("marks", "lens")}, indent=1))


def power_summary(plog, marks):
    recs = [json.loads(l) for l in open(plog)]
    ts = np.array([r["t"] for r in recs])
    pw = np.array([r.get("PSTR", 0.0) for r in recs])
    mk = dict(marks)

    def avg(a, b):
        s = (ts > a) & (ts <= b)
        return float(pw[s].mean()) if s.any() else None
    out = {"idle_w": avg(mk["idle"], mk["idle_end"])}
    names = [n for n, _ in marks]
    for n, t in marks:
        if n.startswith(("prefill_", "decode_")):
            nxt = marks[names.index(n) + 1][1]
            out[n] = {"w": avg(t, nxt), "s": nxt - t}
    return out


if __name__ == "__main__":
    main()
