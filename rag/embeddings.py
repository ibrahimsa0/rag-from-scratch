import math
from collections import Counter

import numpy as np

from .text import tokenize


class TfidfEmbedder:
    name = "tfidf"
    min_score = 0.20

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        df: Counter = Counter()
        for t in texts:
            tokens = set(tokenize(t))
            df.update(tokens)

        terms = sorted(df)
        self.vocab = {}
        for i, t in enumerate(terms):
            self.vocab[t] = i

        n = len(texts)
        idf_values = []
        for t in terms:
            score = math.log((1 + n) / (1 + df[t])) + 1
            idf_values.append(score)

        self.idf = np.array(idf_values, dtype=np.float32)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)

        for row, t in enumerate(texts):
            counts = Counter(tokenize(t))
            for tok, count in counts.items():
                j = self.vocab.get(tok)
                if j is not None:
                    tf = 1 + math.log(count)
                    mat[row, j] = tf * self.idf[j]

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def state(self) -> dict:
        return {
            "vocab": self.vocab,
            "idf": self.idf.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict) -> "TfidfEmbedder":
        e = cls()
        e.vocab = state["vocab"]
        e.idf = np.array(state["idf"], dtype=np.float32)
        return e


class SentenceTransformerEmbedder:
    name = "st"
    min_score = 0.30
    MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit("Bu seçenek için: pip install sentence-transformers")

        self.model = SentenceTransformer(self.MODEL)

    def fit(self, texts):
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return np.asarray(embeddings, dtype=np.float32)

    def state(self) -> dict:
        return {}

    @classmethod
    def from_state(cls, state: dict):
        return cls()


EMBEDDERS = {
    "tfidf": TfidfEmbedder,
    "st": SentenceTransformerEmbedder,
}


def get_embedder(name: str):
    if name not in EMBEDDERS:
        options = list(EMBEDDERS)
        raise SystemExit(f"Bilinmeyen embedder: {name}. Seçenekler: {options}")

    embedder_cls = EMBEDDERS[name]
    return embedder_cls()
