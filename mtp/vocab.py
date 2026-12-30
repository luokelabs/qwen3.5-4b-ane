"""Draft vocabulary for the MTP head: the NV most frequent token ids over the calibration token data (chat, Chinese,
WikiText), ties (unseen tokens) broken by id (earlier BPE merges first). -> work/mtp_vocab.npy (int32, sorted by rank)

    python mtp/vocab.py [NV=65536]
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
NV = int(sys.argv[1]) if len(sys.argv) > 1 else 65536
ids = np.concatenate([np.load(ROOT / f"work/data/{f}").reshape(-1)
                      for f in ("chat_cal_rows.npy", "zh_cal_rows.npy", "qwen38_train_ids.npy")])
cnt = np.bincount(ids[(ids >= 0) & (ids < 248320)], minlength=248320)
order = np.lexsort((np.arange(248320), -cnt))[:NV].astype(np.int32)
np.save(ROOT / "work/mtp_vocab.npy", order)
print(NV, "ids saved; covers", round(float(cnt[order].sum() / cnt.sum()), 4), "of the calibration tokens")
