"""The MTP layer as a Core AI program on the ANE (export/mtp_build.py): same interface as mtp_host.MTPHost for drafting.

    M = MTPAne(build_dir, emb)                    # final_w: the main model's final-norm weight (default <build>/final_norm.npy)
    yn = M.commit(h_main_rows, next_tokens)       # append to the MTP history; yn = mtp.norm(y) per row
    yn = M.tree(tokens, parents, hn_in, depth)    # draft rows (not kept): yn per row
yn is both the head input (through head_rows) and the hidden a child row continues from.
"""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from tree_ane import B, COMPUTE, NEG  # noqa: E402


class MTPAne:
    def __init__(self, build, emb, final_w=None, rot=64, theta=1e7):
        import json
        from pathlib import Path
        build = Path(build)
        man = json.loads((build / "manifest.json").read_text())
        self.Ts, self.KVN = man["Ts"], man["KV"]
        self.parts = man.get("head_parts", 0)
        self.vocab = np.asarray(man["vocab"]) if man.get("vocab") else None
        self.model = B.Model(str(build / man["file"]), compute=COMPUTE)
        if final_w is None:
            final_w = np.load(build / "final_norm.npy")
        self.emb, self.fw = emb, final_w.astype(np.float32)
        self.inv = 1.0 / theta ** (np.arange(0, rot, 2) / rot)
        f0 = self.model.function(f"t{self.Ts[0]}")
        self.k, self.v, self.mask = f0.buffer("input", "k"), f0.buffer("input", "v"), f0.buffer("input", "mask")
        self.e = {}
        for T in self.Ts:
            fn = self.model.function(f"t{T}")
            io = {n: fn.buffer("input", n) for n in ("e", "hn", "cos", "sin", "anc")}
            ou = {n: fn.buffer("output", n) for n in ["yn", "k_new", "v_new"] + [f"l{i}" for i in range(self.parts)]}
            b = fn.bind({**io, "mask": self.mask, "k": self.k, "v": self.v}, ou)
            self.e[T] = {"plan": B.Plan([b]), "io": {k: x.np for k, x in io.items()}, "out": {k: x.np for k, x in ou.items()},
                         "keep": (io, ou)}
        self.n = 0
        self.calls = 0

    def reset(self):
        self.n = 0

    def _run(self, toks, hn, pos, parents):
        n = len(toks)
        T = next(t for t in self.Ts if t >= n)
        e = self.e[T]
        io = e["io"]
        io["e"][...] = 0
        io["e"][0, :, 0, :n] = self.emb[np.asarray(toks)].T
        io["hn"][...] = 0
        io["hn"][0, :, 0, :n] = hn.T
        p = np.zeros(T)
        p[:n] = pos
        ang = np.concatenate([np.outer(p, self.inv)] * 2, axis=1)
        io["cos"][...] = np.cos(ang)
        io["sin"][...] = np.sin(ang)
        anc = io["anc"]
        anc[...] = 0
        for i, par in enumerate(parents):
            if par >= 0:
                anc[i, :] = anc[par, :]
            anc[i, i] = 1
        for i in range(n, T):
            anc[i, i] = 1
        m = self.mask.np
        m[...] = NEG
        m[0, :self.n] = 0
        e["plan"].run()
        self.calls += 1
        self._last = e
        return e, n

    def top(self, rows, k):
        """Top-k draft tokens (vocabulary ids) per row of the last call, from the built-in draft head."""
        e = self._last
        lg = np.concatenate([e["out"][f"l{i}"][0, :, 0, :][:, rows].T for i in range(self.parts)], 1).astype(np.float32)
        if k == 1:
            r = np.argmax(lg, 1)[:, None]
        else:
            r = np.argpartition(-lg, k, 1)[:, :k]
            r = np.take_along_axis(r, np.argsort(-np.take_along_axis(lg, r, 1), 1), 1)
        return self.vocab[r]

    def commit(self, h, toks):
        """h (k, H) main rows before the final norm; toks (k,) the token after each. Rows form a chain; appended."""
        k = len(toks)
        out = []
        for a in range(0, k, max(self.Ts)):                 # long prompts: chains of up to max(T) rows
            hh, tt = h[a:a + max(self.Ts)], toks[a:a + max(self.Ts)]
            c = len(tt)
            e, _ = self._run(tt, hh * self.fw, np.arange(self.n, self.n + c), list(range(-1, c - 1)))
            o = e["out"]
            self.k.np[:, self.n:self.n + c] = o["k_new"][:, :c]
            self.v.np[:, self.n:self.n + c] = o["v_new"][:, :c]
            self.n += c
            self.last_row = c - 1                          # row of the newest committed position in the last call
            out.append(o["yn"][0, :, 0, :c].T.astype(np.float32))
        return np.concatenate(out)

    def tree(self, toks, parents, hn, depth):
        """Draft rows (topological order, parent = row index or -1 for the position right after the history):
        hn (n, H) what each row continues from (the parent's yn; for depth-1 rows the last committed yn).
        Returns yn (n, H). Nothing is kept."""
        e, n = self._run(toks, hn, self.n + np.asarray(depth) - 1, parents)
        return e["out"]["yn"][0, :, 0, :n].T.astype(np.float32)
