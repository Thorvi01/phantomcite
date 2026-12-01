"""Hybrid retrieval: BM25 (keywords) + FAISS (meaning), merged with reciprocal rank fusion."""
from collections import defaultdict

import bm25s
import faiss

from . import config
from .data import read_jsonl


class HybridRetriever:
    def __init__(self, embedder):
        self.passages = read_jsonl(config.PASSAGES_PATH)
        self.embedder = embedder
        self.index = faiss.read_index(str(config.FAISS_PATH))
        self.bm25 = bm25s.BM25.load(str(config.BM25_DIR))

    def _dense(self, query, n):
        qv = self.embedder.encode([config.QUERY_PREFIX + query], normalize_embeddings=True,
                                  convert_to_numpy=True).astype("float32")
        _, ids = self.index.search(qv, n)
        return [int(i) for i in ids[0] if i >= 0]

    def _sparse(self, query, n):
        try:
            ids, _ = self.bm25.retrieve(bm25s.tokenize([query], stopwords="en"), k=n)
            return [int(i) for i in ids[0]]
        except Exception:  # e.g. the query is only stopwords
            return []

    def search(self, query, k=config.TOP_K, mode="hybrid", pool=50, rrf_k=60):
        if mode == "dense":
            ranked = self._dense(query, k)
        elif mode == "bm25":
            ranked = self._sparse(query, k)
        else:
            scores = defaultdict(float)
            for ids in (self._dense(query, pool), self._sparse(query, pool)):
                for rank, pid in enumerate(ids):
                    scores[pid] += 1.0 / (rrf_k + rank + 1)
            ranked = sorted(scores, key=scores.get, reverse=True)
        return [self.passages[p] for p in ranked[:k]]
