"""Embedding backends.

* ``LSAEmbedder`` (default, fully offline): TF-IDF + truncated SVD (latent semantic analysis) fitted
  on the project corpus.  Gives dense, normalised vectors with some synonym/co-occurrence awareness.
* ``SBertEmbedder`` (optional): sentence-transformers.  Used automatically when
  ``COACH_EMBEDDER=sbert`` is set and the model can be loaded (needs internet the first time).
"""
from __future__ import annotations
import os
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize as sk_normalize
from .config import MODEL_DIR
from .taxonomy import SKILLS, ALIAS_TO_SKILL
from .logging_setup import get_logger

log = get_logger("embeddings")


class LSAEmbedder:
    name = "lsa"

    def __init__(self, n_components: int = 128):
        self.n_components = n_components
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=r"(?u)\b[\w+#./-]+\b", stop_words="english")
        self.svd = None

    def fit(self, texts):
        X = self.vec.fit_transform(texts)
        k = max(2, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=42)
        self.svd.fit(X)
        return self

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        X = self.vec.transform(texts)
        Z = self.svd.transform(X)
        # concat a little of the sparse space so rare technical terms are not lost
        return sk_normalize(Z)

    def save(self, path):
        joblib.dump(self, path)


class TfidfDenseEmbedder:
    """Baseline for the embedding comparison: plain TF-IDF vectors (no latent semantics), returned dense."""
    name = "tfidf"

    def __init__(self, max_features: int = 3000):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", max_features=max_features, token_pattern=r"(?u)\b[\w+#./-]+\b")

    def fit(self, texts):
        self.vec.fit(texts)
        return self

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return sk_normalize(self.vec.transform(texts).toarray())


class SBertEmbedder:
    name = "sbert"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True))


def corpus_for_fitting():
    """Texts the embedder is fitted on: question bank + synthetic resumes/JDs + skill descriptions."""
    from .data_loader import load_all
    d = load_all()
    texts = list(d["questions"]["question"]) + list(d["questions"]["key_points"].fillna("").str.replace(";", ". "))
    texts += list(d["resumes"]["text"].sample(min(300, len(d["resumes"])), random_state=1))
    texts += list(d["jds"]["text"])
    texts += [f"{k} {' '.join(v['aliases'])} {' '.join(v['related'])}" for k, v in SKILLS.items()]
    return texts


_CACHE = {}


def set_embedder(emb):
    """Override the active embedder (used by the embedding-model comparison)."""
    _CACHE["emb"] = emb


def get_embedder(refit: bool = False):
    if "emb" in _CACHE and not refit:
        return _CACHE["emb"]
    if os.environ.get("COACH_EMBEDDER", "").lower() == "sbert":
        try:
            _CACHE["emb"] = SBertEmbedder()
            return _CACHE["emb"]
        except Exception as e:  # pragma: no cover
            log.warning("SBERT unavailable, falling back to LSA: %s", type(e).__name__)
    path = MODEL_DIR / "lsa_embedder.joblib"
    if path.exists() and not refit:
        _CACHE["emb"] = joblib.load(path)
    else:
        MODEL_DIR.mkdir(exist_ok=True, parents=True)
        emb = LSAEmbedder().fit(corpus_for_fitting())
        emb.save(path)
        _CACHE["emb"] = emb
    return _CACHE["emb"]


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip(a @ b.T, -1, 1)
