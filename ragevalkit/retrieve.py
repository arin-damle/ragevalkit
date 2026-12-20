import json
import re
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_chunks(path="indexes/chunks.jsonl"):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    def __init__(self, chunks):
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class DenseRetriever:
    def __init__(self, chunks, model_name=DENSE_MODEL, cache_dir="indexes", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)
        cache = Path(cache_dir) / f"dense_{model_name.split('/')[-1]}.npy"
        emb = np.load(cache) if cache.exists() else None
        if emb is None or len(emb) != len(chunks):
            emb = self.model.encode([c["text"] for c in chunks], batch_size=64,
                                    normalize_embeddings=True, show_progress_bar=True)
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, emb)
        self.emb = emb

    def search(self, query, k=10):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


def rrf(rankings, k=60):
    """Reciprocal rank fusion of several ranked lists of (index, score)."""
    fused = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])


class Retriever:
    MODES = ("bm25", "dense", "hybrid", "hybrid+rerank")

    def __init__(self, chunks, device=None):
        self.chunks = chunks
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.bm25 = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, device=self.device)
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANK_MODEL, device=self.device)
        return self._reranker

    def search(self, query, mode="hybrid+rerank", k=5, candidates=30):
        if mode == "bm25":
            return self.bm25.search(query, k)
        if mode == "dense":
            return self.dense.search(query, k)
        fused = rrf([self.bm25.search(query, candidates),
                     self.dense.search(query, candidates)])
        if mode == "hybrid":
            return fused[:k]
        if mode == "hybrid+rerank":
            idxs = [i for i, _ in fused[:candidates]]
            scores = self.reranker.predict([(query, self.chunks[i]["text"]) for i in idxs])
            order = np.argsort(-scores)[:k]
            return [(idxs[j], float(scores[j])) for j in order]
        raise ValueError(f"Unknown mode: {mode}")