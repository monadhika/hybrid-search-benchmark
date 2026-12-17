"""Late-interaction (ColBERT) leg for the WANDS benchmark.

Encodes every product and query with a PyLate ColBERT model, then scores every query against
every product with exact MaxSim (no PLAID/approximate index), so results reflect the model, not
the index. Saves a (queries x products) score matrix that evaluate.py loads as the dense leg.

    python bench/colbert_scores.py data/wands bench [model]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pylate import models

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MODEL = sys.argv[3] if len(sys.argv) > 3 else "lightonai/GTE-ModernColBERT-v1"
TAG = MODEL.split("/")[-1]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

p = pd.read_csv(DATA / "product.csv", sep="\t").fillna("")
q = pd.read_csv(DATA / "query.csv", sep="\t")
docs = (p.product_name + ". " + p.product_class + ". " + p["category hierarchy"] + ". " + p.product_description).tolist()

m = models.ColBERT(model_name_or_path=MODEL, device=DEV, document_length=256)
cache = OUT / f"docs_{TAG}.npz"
if cache.exists():  # token vectors are expensive to recompute: cache them
    z = np.load(cache)
    D, t_docs = np.split(z["flat"], z["offsets"][1:-1]), float(z["t_docs"])
else:
    t0 = time.time()
    D = m.encode(docs, is_query=False, batch_size=64, show_progress_bar=True)
    t_docs = time.time() - t0
    np.savez(cache, flat=np.concatenate(D).astype(np.float16), offsets=np.cumsum([0] + [len(d) for d in D]), t_docs=t_docs)
Q = m.encode(q["query"].tolist(), is_query=True, batch_size=128)

dim = D[0].shape[1]
ntok = np.array([d.shape[0] for d in D])
# zero-pad queries to one length: a zero query vector adds exactly 0 to MaxSim
Lq = max(x.shape[0] for x in Q)
Qt = torch.zeros((len(Q), Lq, dim), device=DEV, dtype=torch.float16)
for i, x in enumerate(Q):
    Qt[i, :x.shape[0]] = torch.tensor(x, dtype=torch.float16)

S = np.zeros((len(Q), len(D)), dtype=np.float32)
B = 128
t0 = time.time()
for s in range(0, len(D), B):
    chunk = D[s:s + B]
    L = max(x.shape[0] for x in chunk)
    Dt = torch.zeros((len(chunk), L, dim), device=DEV, dtype=torch.float16)
    mask = torch.zeros((len(chunk), L), device=DEV, dtype=torch.bool)
    for i, x in enumerate(chunk):
        Dt[i, :x.shape[0]] = torch.tensor(x, dtype=torch.float16)
        mask[i, :x.shape[0]] = True
    sim = torch.einsum("qtd,nld->qntl", Qt, Dt)                      # (Q, N, Tq, L)
    sim = sim.masked_fill(~mask[None, :, None, :], -1e4)
    S[:, s:s + B] = sim.max(-1).values.float().sum(-1).cpu().numpy()  # MaxSim
t_score = time.time() - t0

np.save(OUT / f"scores_{TAG}.npy", S)
stats = {"model": MODEL, "dim": int(dim), "docs": len(D), "doc_tokens_total": int(ntok.sum()),
         "doc_tokens_mean": round(float(ntok.mean()), 1), "doc_tokens_p95": int(np.percentile(ntok, 95)),
         "index_fp16_mb": round(ntok.sum() * dim * 2 / 2**20, 1),
         "single_vector_768_fp16_mb": round(len(D) * 768 * 2 / 2**20, 1),
         "encode_docs_s": round(t_docs, 1), "exhaustive_score_s": round(t_score, 1), "device": DEV}
json.dump(stats, open(OUT / f"stats_{TAG}.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
