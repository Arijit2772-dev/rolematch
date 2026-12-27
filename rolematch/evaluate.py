"""Compare BM25, embeddings and the hybrid on 40 plain-language requests.

Labels are weak: a posting counts as relevant when its TITLE matches the request's pattern. Requests
were written before any result was seen and avoid the title's own words, as a person would who does
not know the job's name. Nothing was tuned on them.
Usage: python -m rolematch.evaluate
"""
import json, math, pathlib, re, time
import numpy as np
from .ingest import DATA
from .search import load

QUERIES = json.loads((pathlib.Path(__file__).parent / "queries.json").read_text())
MODES = ("bm25", "dense", "hybrid")

def metrics(ranked: list[int], relevant: set[int], k: int = 10) -> dict:
    hits = [1 if i in relevant else 0 for i in ranked[:k]]
    ideal = sum(1 / math.log2(p + 2) for p in range(min(k, len(relevant))))
    return {"ndcg": sum(h / math.log2(p + 2) for p, h in enumerate(hits)) / ideal,
            "precision": sum(hits) / k,
            "mrr": next((1 / (p + 1) for p, h in enumerate(hits) if h), 0.0)}

def paired_bootstrap(a, b, runs: int = 5000, seed: int = 0) -> tuple[float, float]:
    d = np.array(a) - np.array(b)
    means = np.random.default_rng(seed).choice(d, (runs, len(d))).mean(axis=1)
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))

def main():
    index = load(DATA)
    rows = {m: [] for m in MODES}; ms = {m: [] for m in MODES}; used = skipped = 0
    for q in QUERIES:
        rel = {i for i, j in enumerate(index.jobs) if re.search(q["title"], j["title"], re.I)}
        if len(rel) < 3: skipped += 1; continue
        used += 1
        for m in MODES:
            t = time.perf_counter(); r = index.rank(q["want"], m); ms[m].append((time.perf_counter() - t) * 1000)
            rows[m].append(metrics(r, rel))
    out = {"jobs": len(index.jobs), "passages": len(index.owner), "queries": used, "skipped": skipped, "modes": {}}
    for m in MODES:
        out["modes"][m] = {k: round(float(np.mean([r[k] for r in rows[m]])), 3) for k in rows[m][0]} | {"median_ms": round(float(np.median(ms[m])), 1)}
    nd = {m: [r["ndcg"] for r in rows[m]] for m in MODES}
    out["ndcg_diff_95ci"] = {f"{a}-{b}": [round(x, 3) for x in paired_bootstrap(nd[a], nd[b])] for a, b in (("dense", "bm25"), ("hybrid", "bm25"), ("hybrid", "dense"))}
    (pathlib.Path(__file__).resolve().parent.parent / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

if __name__ == "__main__": main()
