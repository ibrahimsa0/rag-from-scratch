import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import EMBEDDERS, get_embedder
from .text import tokenize


class BM25:
    """Anahtar kelime puanlama"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def fit(self, texts: list[str]) -> "BM25":
        self.tfs = []
        for t in texts:
            tokens = tokenize(t)
            tf = Counter(tokens)
            self.tfs.append(tf)

        lengths = []
        for tf in self.tfs:
            total = sum(tf.values())
            lengths.append(total)
        self.lens = np.array(lengths, dtype=np.float32)

        if len(texts) > 0:
            self.avgdl = float(self.lens.mean())
        else:
            self.avgdl = 0.0

        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())

        n = len(texts)
        self.idf = {}
        for t, d in df.items():
            idf_score = math.log(1 + (n - d + 0.5) / (d + 0.5))
            self.idf[t] = idf_score

        return self

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs), dtype=np.float32)
        query_tokens = set(tokenize(query))

        for tok in query_tokens:
            idf = self.idf.get(tok)
            if idf is None:
                continue

            for i, tf in enumerate(self.tfs):
                f = tf.get(tok, 0)
                if f:
                    length_ratio = self.lens[i] / self.avgdl
                    denom = f + self.k1 * (1 - self.b + self.b * length_ratio)
                    out[i] += idf * f * (self.k1 + 1) / denom

        return out


@dataclass
class Hit:
    chunk: dict
    score: float        # sıralama puanı (moda göre)
    vec_score: float    # cosine benzerliği
    bm25_score: float   # anahtar kelime puanı


class Index:
    def __init__(self, chunks: list[dict], embedder, vectors: np.ndarray):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = vectors

        texts = []
        for c in chunks:
            texts.append(c["text"])
        self.bm25 = BM25().fit(texts)

    # oluşturma, kaydetme, yükleme
    @classmethod
    def build(cls, chunks: list[dict], embedder_name: str = "tfidf") -> "Index":
        embedder = get_embedder(embedder_name)
        texts = []
        for c in chunks:
            texts.append(c["text"])
        embedder.fit(texts)
        vectors = embedder.encode(texts)
        return cls(chunks, embedder, vectors)

    def save(self, folder: str) -> None:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)

        np.save(path / "vectors.npy", self.vectors)

        chunks_json = json.dumps(self.chunks, ensure_ascii=False, indent=1)
        (path / "chunks.json").write_text(chunks_json, encoding="utf-8")

        meta = {
            "embedder": self.embedder.name,
            "state": self.embedder.state(),
        }
        meta_json = json.dumps(meta, ensure_ascii=False)
        (path / "meta.json").write_text(meta_json, encoding="utf-8")

    @classmethod
    def load(cls, folder: str) -> "Index":
        path = Path(folder)
        meta_path = path / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"'{folder}' içinde index yok. Önce çalıştır: python main.py index")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embedder_cls = EMBEDDERS[meta["embedder"]]
        embedder = embedder_cls.from_state(meta["state"])

        chunks_text = (path / "chunks.json").read_text(encoding="utf-8")
        chunks = json.loads(chunks_text)

        vectors = np.load(path / "vectors.npy")
        return cls(chunks, embedder, vectors)

    def search(self, query: str, k: int = 4, mode: str = "hybrid") -> list[Hit]:
        query_vec = self.embedder.encode([query])[0]
        vec = self.vectors @ query_vec      # cosine (vektörler normalize)
        kw = self.bm25.scores(query)

        if mode == "vector":
            final = vec
            top_indices = np.argsort(-vec)[:k]
            order = [i for i in top_indices if vec[i] > 0]
        elif mode == "bm25":
            final = kw
            top_indices = np.argsort(-kw)[:k]
            order = [i for i in top_indices if kw[i] > 0]
        elif mode == "hybrid":
            final = self._rrf(vec, kw)
            top_indices = np.argsort(-final)[:k]
            order = [i for i in top_indices if final[i] > 0]
        else:
            raise ValueError("mode: vector | bm25 | hybrid")

        hits = []
        for i in order:
            hit = Hit(
                chunk=self.chunks[i],
                score=float(final[i]),
                vec_score=float(vec[i]),
                bm25_score=float(kw[i]),
            )
            hits.append(hit)
        return hits

    @staticmethod
    def _rrf(vec: np.ndarray, kw: np.ndarray, pool: int = 20, c: int = 60) -> np.ndarray:
        """Reciprocal Rank Fusion"""
        fused = np.zeros(len(vec), dtype=np.float32)
        # Puanı 0 olan (hiç eşleşmeyen) parçalar sıralamaya girmez; yoksa "şans eseri" sonuç çıkar.
        for scores in (vec, kw):
            top_indices = np.argsort(-scores)[:pool]
            for rank, i in enumerate(top_indices):
                if scores[i] > 0:
                    fused[i] += 1.0 / (c + rank + 1)
        return fused

    def is_relevant(self, hits: list[Hit]) -> bool:
        """Getirilen parçalar soruyla gerçekten ilgili mi kontrolu"""
        if not hits:
            return False

        best_vec = max(h.vec_score for h in hits)
        return best_vec >= self.embedder.min_score