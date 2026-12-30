"""deq() of eval/fq_eval.py: an export matrix (int8 / bf16 / LUT + scale) as a float32 array."""
import numpy as np


def deq(t, k):
    s = t[f"{k}.scale"].astype(np.float32).reshape(-1, 1)
    if f"{k}.int8" in t:
        return t[f"{k}.int8"].astype(np.float32) * s
    if f"{k}.weight" in t:
        return t[f"{k}.weight"].astype(np.float32)
    lut, idx = t[f"{k}.lut"].astype(np.float32), t[f"{k}.idx"].astype(np.int64)
    cd = lut.shape[1]
    w = lut[idx]                                     # (Cout/cd, Cin, cd)
    return w.transpose(0, 2, 1).reshape(-1, idx.shape[1]) * s
