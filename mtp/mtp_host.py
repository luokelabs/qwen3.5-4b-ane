"""Qwen3.5 MTP layer on the host CPU (numpy fp32 through Accelerate), for drafting with the ANE tree build.

MTP (as Qwen3-Next / vLLM; checked against eval/mtp_accept.py): for a position i with the main model's last hidden
h[i] (after its final norm) and the next token t[i+1]:
    x = fc([pre_fc_norm_embedding(embed(t[i+1])) ; pre_fc_norm_hidden(h[i])])
    y = decoder layer (gated full attention + MLP) over the MTP KV history       -> predicts t[i+2] via norm + head
Its own output y (before norm) stands in for h one step further (recursive drafts).

The MTP KV history holds every position whose h and next token are known (committed). Draft nodes keep their own
k / v and attend to the history plus their ancestors. The vocabulary head is not here: `head` is a callable taking
normed rows (n, H) and returning logits (n, V) (the ANE head of the tree build, see draft.py).
"""
import numpy as np

EPS = 1e-6


def ftz(x):
    """Flush tiny values to 0: subnormal floats make the CPU matmul ~20x slower."""
    x[np.abs(x) < 1e-30] = 0
    return x


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


class MTPHost:
    NH, NKV, HD, ROT, THETA = 16, 4, 256, 64, 1e7

    def __init__(self, npz, emb, maxlen=4096):
        z = np.load(npz)
        f = lambda k: np.ascontiguousarray(z[k].astype(np.float32))  # noqa: E731
        self.fc = f("fc.weight").T                       # (2H, H)
        self.wq, self.wk, self.wv, self.wo = (f(f"self_attn.{n}_proj.weight").T for n in "qkvo")
        self.qn, self.kn = f("self_attn.q_norm.weight"), f("self_attn.k_norm.weight")
        self.ln1, self.ln2 = f("input_layernorm.weight"), f("post_attention_layernorm.weight")
        self.wg, self.wu, self.wd = f("mlp.gate_proj.weight").T, f("mlp.up_proj.weight").T, f("mlp.down_proj.weight").T
        self.nE, self.nH, self.nO = f("pre_fc_norm_embedding.weight"), f("pre_fc_norm_hidden.weight"), f("norm.weight")
        self.final = f("final_norm")
        self.emb = emb                                   # (V, H) fp16 table
        self.inv = 1.0 / self.THETA ** (np.arange(0, self.ROT, 2) / self.ROT)
        self.K = np.zeros((maxlen, self.NKV, self.HD), np.float32)
        self.V = np.zeros((maxlen, self.NKV, self.HD), np.float32)
        self.n = 0

    def reset(self):
        self.n = 0

    def _rope(self, x, pos):                             # x (n, heads, HD); rotate-half on the first ROT dims
        ang = np.outer(pos, self.inv)                    # (n, ROT/2)
        c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        h = self.ROT // 2
        a, b = x[..., :h].copy(), x[..., h:self.ROT].copy()
        x[..., :h] = a * c - b * s
        x[..., h:self.ROT] = b * c + a * s
        return x

    def _qkv(self, x, pos):
        n = len(x)
        hn = rms(x, self.ln1)
        qg = (hn @ self.wq).reshape(n, self.NH, 2 * self.HD)
        q, gate = qg[..., :self.HD], qg[..., self.HD:].reshape(n, -1)
        k = (hn @ self.wk).reshape(n, self.NKV, self.HD)
        v = (hn @ self.wv).reshape(n, self.NKV, self.HD)
        q = self._rope(rms(q, self.qn), pos)
        k = self._rope(rms(k, self.kn), pos)
        return q, k, v, gate

    def _finish(self, x, att, gate):
        n = len(x)
        assert att.dtype == np.float32 and x.dtype == np.float32
        h = x + ftz(att.reshape(n, -1) * (1 / (1 + np.exp(-gate)))) @ self.wo
        m = rms(h, self.ln2)
        g = m @ self.wg
        return h + ftz((g / (1 + np.exp(-g))) * (m @ self.wu)) @ self.wd

    def _attend(self, q, Ks, Vs, mask):
        """q (n, NH, HD); Ks/Vs (L, NKV, HD); mask (n, L) bool (True = may attend)."""
        rep = self.NH // self.NKV
        Kh = np.repeat(Ks, rep, axis=1)                  # (L, NH, HD)
        Vh = np.repeat(Vs, rep, axis=1)
        s = np.einsum("nhd,lhd->hnl", q, Kh) * float(self.HD ** -0.5)
        s = np.where(mask[None], s, -1e30)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        return np.einsum("hnl,lhd->nhd", s, Vh).astype(np.float32)

    def inputs(self, h, toks):
        """h (n, H) main last hidden BEFORE the final norm (any scale), toks (n,) next tokens -> x (n, H)."""
        hn = rms(rms(np.asarray(h, np.float32), self.final), self.nH)
        e = rms(self.emb[np.asarray(toks)].astype(np.float32), self.nE)
        return np.concatenate([e, hn], -1) @ self.fc

    def commit(self, h, toks):
        """Append positions n..n+k-1 (causal among themselves). Returns y (k, H)."""
        x = self.inputs(h, toks)
        k_ = len(x)
        pos = np.arange(self.n, self.n + k_)
        q, k, v, gate = self._qkv(x, pos)
        self.K[self.n:self.n + k_], self.V[self.n:self.n + k_] = k, v
        L = self.n + k_
        mask = np.arange(L)[None, :] <= pos[:, None]
        att = self._attend(q, self.K[:L], self.V[:L], mask)
        self.n = L
        return self._finish(x, att, gate)

    def spec(self, x, depth, anc_kv):
        """Draft rows at depth d (1 = the position right after the history): x (n, H) inputs, anc_kv list per row of
        (k, v) arrays of its draft ancestors (oldest first). Returns y (n, H) and this level's (k, v) per row."""
        n = len(x)
        pos = np.full(n, self.n + depth - 1)
        q, k, v, gate = self._qkv(x, pos)
        att = np.empty_like(q)
        for r in range(n):
            ks = [self.K[:self.n]] + [a[0][None] for a in anc_kv[r]] + [k[r:r + 1]]
            vs = [self.V[:self.n]] + [a[1][None] for a in anc_kv[r]] + [v[r:r + 1]]
            Ks, Vs = np.concatenate(ks), np.concatenate(vs)
            att[r:r + 1] = self._attend(q[r:r + 1], Ks, Vs, np.ones((1, len(Ks)), bool))
        return self._finish(x, att, gate), [(k[r], v[r]) for r in range(n)]

    def head_in(self, y):
        """Rows to give the vocabulary head: the MTP norm of y."""
        return rms(y, self.nO)
