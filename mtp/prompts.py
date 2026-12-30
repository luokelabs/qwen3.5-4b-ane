"""Prompt sets for the MTP tests: PSET=chat (the 12 chats) or long (4 WikiText-2 passages of LONG_N tokens, then
"Summarize the text above in a few sentences."). Also MARKS: append per-mode time windows for the power log."""
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get(tok_dir):
    k = int(os.environ.get("N_PROMPTS", "99"))
    names, ids = _get(tok_dir)
    return names[:k], ids[:k]


def _get(tok_dir):
    from greedy_cmp import PROMPTS, chat_ids
    pset = os.environ.get("PSET", "chat")
    if pset == "chat":
        return [p[:24] for p in PROMPTS], chat_ids(tok_dir)[1]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    n = int(os.environ.get("LONG_N", "1700"))
    wt = tok.encode((ROOT / "work/data/wiki2_test.txt").read_text()[:400000], add_special_tokens=False)
    names, ids = [], []
    for i in range(4):
        text = tok.decode(wt[3000 + i * (n + 500):3000 + i * (n + 500) + n])
        s = tok.apply_chat_template([{"role": "user", "content": text + "\n\nSummarize the text above in a few sentences."}],
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids.append(tok.encode(s, add_special_tokens=False))
        names.append(f"wiki{i} {len(ids[-1])} tok")
    return names, ids


def mark(mode, t0, t1, tokens):
    p = os.environ.get("MARKS")
    if p:
        with open(p, "a") as f:
            f.write(json.dumps({"mode": mode, "t0": t0, "t1": t1, "tokens": tokens}) + "\n")


now = time.time
