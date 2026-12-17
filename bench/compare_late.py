"""Late interaction vs hybrid on WANDS.

Runs evaluate.py once with the bge-base single-vector leg and once with the ColBERT leg, then adds:
  - ColBERT reranking the candidates of the bge hybrid (union of BM25 and bge top-100)
  - a three-way single-pass blend (BM25 + bge + ColBERT), weights tuned by 5-fold CV
  - per-slice nDCG@10, paired bootstrap 95% CIs, wins/losses, and the exact-match trap

    python bench/compare_late.py data/wands bench [colbert-tag] > results_late.json
"""
import contextlib
import io
import itertools
import json
import runpy
import sys

import numpy as np

DATA, BENCH = sys.argv[1], sys.argv[2]
CTAG = sys.argv[3] if len(sys.argv) > 3 else "GTE-ModernColBERT-v1"


def run(tag):
    sys.argv = ["evaluate.py", DATA, BENCH, tag]
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path("bench/evaluate.py", run_name="compare")


G = run("bge-base-en-v1.5")
C = run(CTAG)
qids, ndcg, rel, topk = G["qids"], G["ndcg"], G["rel"], G["topk"]
fold_of, FOLDS, K = G["fold_of"], G["FOLDS"], G["K"]
NB, NV_bge, NV_col = G["NB"], G["NV"], C["NV"]
COL = C["VE"]

res = {
    "BM25 only": G["res"]["BM25 only"],
    "bge-base (single vector)": G["res"]["Vector only"],
    "ColBERT only": C["res"]["Vector only"],
    "Hybrid BM25 + bge: RRF": G["res"]["RRF (k=60)"],
    "Hybrid BM25 + bge: single-pass": G["res"]["Single-pass hybrid, one α"],
    "Hybrid BM25 + bge: learned ranker": G["res"]["Learned ranker on both legs"],
    "Hybrid BM25 + ColBERT: RRF": C["res"]["RRF (k=60)"],
    "Hybrid BM25 + ColBERT: single-pass": C["res"]["Single-pass hybrid, one α"],
}
alphas = {"bge single-pass": G["alphas"]["single"]["all"], "ColBERT single-pass": C["alphas"]["single"]["all"]}

# ColBERT as a reranker over the bge hybrid's candidate set (what most teams would bolt on)
cand = {x: np.array(sorted(set(G["TOP_BM"][x]) | set(G["TOP_VE"][x]))) for x in qids}
res["ColBERT reranks BM25 + bge candidates"] = {x: ndcg(x, cand[x][np.argsort(-COL[x][cand[x]])]) for x in qids}
recall_cand = []
for x in qids:
    ex = {d for d, g in rel[x].items() if g == 2}
    if ex:
        recall_cand.append(len(ex & set(map(int, cand[x]))) / min(len(ex), K))

# three-way single-pass blend, weights on a 0.1 simplex grid, chosen by 5-fold CV
grid = [(a, b, round(1 - a - b, 2)) for a, b in itertools.product(np.round(np.arange(0, 1.01, 0.1), 2), repeat=2) if a + b <= 1.0001]
table = {w: {x: ndcg(x, topk(w[0] * NB[x] + w[1] * NV_bge[x] + w[2] * NV_col[x], 10)) for x in qids} for w in grid}
three, chosen = {}, []
for f in range(FOLDS):
    tr = [x for x in qids if fold_of[x] != f]
    best = max(grid, key=lambda w: np.mean([table[w][x] for x in tr]))
    chosen.append(best)
    for x in qids:
        if fold_of[x] == f:
            three[x] = table[best][x]
res["Three-way: BM25 + bge + ColBERT"] = three
alphas["three-way (bm25, bge, colbert) per fold"] = chosen

groups = {"All queries": qids, **G["slice_of"]}
mean = lambda d, ids: round(float(np.mean([d[x] for x in ids])), 3)
ndcg_table = {m: {g: mean(d, ids) for g, ids in groups.items()} for m, d in res.items()}

rng = np.random.default_rng(1)
Bidx = {g: rng.integers(0, len(ids), (10000, len(ids))) for g, ids in groups.items()}


def diff(a, b, g="All queries"):
    ids = groups[g]
    d = np.array([res[a][x] - res[b][x] for x in ids])
    bs = d[Bidx[g]].mean(1)
    return {"delta_pts": round(d.mean() * 100, 2), "ci95": [round(np.percentile(bs, 2.5) * 100, 2), round(np.percentile(bs, 97.5) * 100, 2)],
            "wins": int((d > 0.1).sum()), "losses": int((d < -0.1).sum())}


pairs = [("ColBERT only", "bge-base (single vector)"), ("ColBERT only", "BM25 only"),
         ("ColBERT only", "Hybrid BM25 + bge: RRF"), ("ColBERT only", "Hybrid BM25 + bge: single-pass"),
         ("Hybrid BM25 + ColBERT: single-pass", "ColBERT only"), ("Hybrid BM25 + ColBERT: RRF", "ColBERT only"),
         ("Hybrid BM25 + ColBERT: single-pass", "Hybrid BM25 + bge: single-pass"),
         ("ColBERT reranks BM25 + bge candidates", "Hybrid BM25 + bge: single-pass"),
         ("Three-way: BM25 + bge + ColBERT", "Hybrid BM25 + bge: single-pass"),
         ("Three-way: BM25 + bge + ColBERT", "Hybrid BM25 + ColBERT: single-pass")]
sig = {f"{a} − {b}": {g: diff(a, b, g) for g in groups} for a, b in pairs}

# exact-match trap: BM25's #1 is an Exact product. Where does it land?
trap_q = [x for x in qids if rel[x].get(int(G["TOP_BM"][x][0]), 0) == 2]
rank_fns = {
    "ColBERT only": lambda x: list(C["TOP_VE"][x]),
    "bge only": lambda x: list(G["TOP_VE"][x]),
    "Hybrid BM25 + bge: RRF": G["rrf"],
    "Hybrid BM25 + ColBERT: RRF": C["rrf"],
    "Hybrid BM25 + ColBERT: single-pass": lambda x: list(topk(float(np.median(alphas["ColBERT single-pass"])) * NV_col[x] + (1 - float(np.median(alphas["ColBERT single-pass"]))) * NB[x], 100)),
}
trap = {}
for m, fn in rank_fns.items():
    pos = []
    for x in trap_q:
        lst = [int(d) for d in fn(x)]
        d0 = int(G["TOP_BM"][x][0])
        pos.append(lst.index(d0) + 1 if d0 in lst else 999)
    trap[m] = {"queries": len(trap_q), "still #1": sum(p == 1 for p in pos), "out of top 3": sum(p > 3 for p in pos), "out of top 10": sum(p > 10 for p in pos)}

# per-query examples where ColBERT and bge disagree most (for the write-up)
qtext = G["qtext"]
gap = sorted(qids, key=lambda x: res["ColBERT only"][x] - res["bge-base (single vector)"][x])
ex = {"ColBERT much worse than bge": [(qtext[x], round(res["ColBERT only"][x], 2), round(res["bge-base (single vector)"][x], 2)) for x in gap[:12]],
      "ColBERT much better than bge": [(qtext[x], round(res["ColBERT only"][x], 2), round(res["bge-base (single vector)"][x], 2)) for x in gap[-12:]],
      "ColBERT worse than BM25 on named": [(qtext[x], round(res["ColBERT only"][x], 2), round(res["BM25 only"][x], 2)) for x in sorted(G["slice_of"]["Named products and brands"], key=lambda x: res["ColBERT only"][x] - res["BM25 only"][x])[:12]]}

print(json.dumps({"colbert": CTAG, "slice_sizes": {g: len(i) for g, i in groups.items()}, "ndcg@10": ndcg_table,
                  "paired_bootstrap": sig, "alphas": alphas, "trap": trap,
                  "exact_recall@100": {"bge": G["rec"], "colbert": C["rec"], "bge-hybrid candidates (union)": round(float(np.mean(recall_cand)), 3)},
                  "top100_overlap_bm25_vs_leg": {"bge": G["overlap"], "colbert": C["overlap"]},
                  "examples": ex}, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
