"""Hybrid search over job postings: BM25 for exact words, embeddings for meaning, fused by rank."""
import hashlib, json, math, pathlib, re
from collections import Counter, defaultdict
import numpy as np

MODEL = "Xenova/bge-small-en-v1.5"  # ONNX export of BAAI/bge-small-en-v1.5
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # from the model card
WORD = re.compile(r"[a-z0-9][a-z0-9+#.]*")
STOP = set("a an the and or of to in for with on at by is are be as we you your our i my me it this that from will "
           "want like work job role who what how not no but can so do".split())

def tokens(text: str) -> list[str]:
    return [w for w in (t.rstrip(".") for t in WORD.findall(text.lower())) if w and w not in STOP]

def passages(job: dict, size: int = 110, limit: int = 8) -> list[str]:
    """Split a posting into ~size-word passages on line breaks; the title leads each one for context."""
    out, cur, n = [], [], 0
    for line in job["text"].split("\n"):
        words = len(line.split())
        if cur and n + words > size:
            out.append(" ".join(cur)); cur, n = [], 0
        cur.append(line); n += words
    if cur: out.append(" ".join(cur))
    return [f"{job['title']}. {p}" for p in (out or [""])[:limit]]

class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.n = len(docs)
        lengths = [len(d) for d in docs]
        avg = (sum(lengths) / self.n if self.n else 0) or 1
        postings = defaultdict(list)
        for i, d in enumerate(docs):
            for w, tf in Counter(d).items():
                postings[w].append((i, tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / avg))))
        self.post = {w: (math.log(1 + (self.n - len(p) + .5) / (len(p) + .5)), p) for w, p in postings.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for w in set(query):
            idf, plist = self.post.get(w, (0, []))
            for i, weight in plist: s[i] += idf * weight
        return s

def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: needs no score calibration between BM25 and cosine similarity."""
    s = defaultdict(float)
    for ranking in rankings:
        for pos, i in enumerate(ranking): s[i] += 1 / (k + pos + 1)
    return sorted(s.items(), key=lambda x: (-x[1], x[0]))

class Embedder:
    """bge-small (8-bit ONNX) run directly on onnxruntime; the sentence vector is the first token's output."""
    def __init__(self):
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json"))
        self.tok.enable_truncation(256); self.tok.enable_padding()
        self.run = onnxruntime.InferenceSession(hf_hub_download(MODEL, "onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])
        self.names = {i.name for i in self.run.get_inputs()}

    def passages(self, texts: list[str], batch: int = 32) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths together means less padding
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            enc = self.tok.encode_batch([texts[i] for i in ids])
            feed = {"input_ids": [e.ids for e in enc], "attention_mask": [e.attention_mask for e in enc], "token_type_ids": [e.type_ids for e in enc]}
            out[ids] = self.run.run(None, {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.names})[0][:, 0]
        return out

    def query(self, text: str) -> np.ndarray: return self.passages([QUERY_PREFIX + text])[0]

class Index:
    def __init__(self, jobs: list[dict], embedder, cache: pathlib.Path | None = None):
        self.jobs, self.embedder = jobs, embedder
        self.bm25 = BM25([tokens(j["title"] + " " + j["title"] + " " + j["text"]) for j in jobs])
        chunks = [(i, p) for i, j in enumerate(jobs) for p in passages(j)]
        self.owner = np.array([i for i, _ in chunks], dtype=int)
        texts = [p for _, p in chunks]
        key = hashlib.sha256(json.dumps([MODEL, texts]).encode()).hexdigest()[:16]
        path = cache / f"vectors-{key}.npy" if cache else None
        if path and path.exists():
            self.vec = np.load(path)
        else:
            self.vec = embedder.passages(texts)
            self.vec /= np.linalg.norm(self.vec, axis=1, keepdims=True) + 1e-9
            if path: np.save(path, self.vec)

    def allowed(self, location: str = "", avoid: tuple[str, ...] = ()) -> np.ndarray:
        """Hard limits are filters applied before ranking, so a good score can never override them."""
        ok = np.ones(len(self.jobs), dtype=bool)
        bad = [re.compile(rf"(?<!\w){re.escape(a.strip().lower())}(?!\w)") for a in avoid if a.strip()]
        for i, j in enumerate(self.jobs):
            if location and location.lower() not in j["location"].lower(): ok[i] = False
            elif any(p.search((j["title"] + "\n" + j["text"]).lower()) for p in bad): ok[i] = False
        return ok

    def rank(self, query: str, mode: str = "hybrid", ok: np.ndarray | None = None, depth: int = 100) -> list[int]:
        ok = np.ones(len(self.jobs), dtype=bool) if ok is None else ok
        def top(s, floor):
            s = np.where(ok, s, -np.inf)
            return [int(i) for i in np.argsort(-s, kind="stable")[:depth] if s[i] > floor]
        lists = []
        if mode in ("bm25", "hybrid"): lists.append(top(self.bm25.scores(tokens(query)), 0))
        if mode in ("dense", "hybrid"):
            q = self.embedder.query(query)
            sims = self.vec @ (q / (np.linalg.norm(q) + 1e-9))
            best = np.full(len(self.jobs), -np.inf)
            np.maximum.at(best, self.owner, sims)          # a job scores as its best passage
            lists.append(top(best, -np.inf))
        return [i for i, _ in rrf(lists)] if len(lists) > 1 else lists[0]

def load(data: pathlib.Path) -> Index:
    jobs = [json.loads(line) for line in open(data / "jobs.jsonl")]
    return Index(jobs, Embedder(), cache=data)
