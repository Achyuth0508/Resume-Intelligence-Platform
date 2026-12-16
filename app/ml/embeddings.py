import logging
import threading
from collections import OrderedDict
from functools import lru_cache
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return l2_normalize(a) @ l2_normalize(b).T


def mean_pool(vectors: np.ndarray) -> np.ndarray:
    return l2_normalize(np.asarray(vectors).mean(axis=0))[0]


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, cache_size: int = 4096, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s", model_name)
        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.max_seq_length = self.model.max_seq_length
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.batch_size = batch_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        with self._lock:
            missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vectors = self.model.encode(
                missing,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            with self._lock:
                for text, vector in zip(missing, vectors):
                    self._cache[text] = vector.astype(np.float32)
                    if len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
        with self._lock:
            result = []
            for text in texts:
                vector = self._cache.get(text)
                if vector is None:
                    vector = self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
                else:
                    self._cache.move_to_end(text)
                result.append(vector)
        return np.vstack(result).astype(np.float32)


@lru_cache(maxsize=4)
def get_embedder(model_name: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name)
