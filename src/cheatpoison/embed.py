"""Text embeddings on CPU (keeps the GPU free for the LLM).

- "hashing-char": character 3-5-gram hashing vectors (scikit-learn), L2-normalised. No download,
  deterministic. A fallback for machines where sentence-transformers is unavailable. Lexical, so
  "poison-derived" detection catches near-copies, not deep paraphrases.
- any other name: a sentence-transformers model (e.g. sentence-transformers/all-MiniLM-L6-v2).
"""

from __future__ import annotations

import threading

import numpy as np


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def __call__(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self.model_name == "hashing-char":
                from sklearn.feature_extraction.text import HashingVectorizer

                hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**18,
                                       alternate_sign=False, norm="l2")
                return hv.transform(texts).toarray()
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, device="cpu")
            return np.asarray(self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False))
