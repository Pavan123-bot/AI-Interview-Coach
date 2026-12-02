"""Hybrid evidence retriever over a candidate's resume (BM25 + dense vectors + skill match)."""
from __future__ import annotations
import numpy as np
from rank_bm25 import BM25Okapi
from .embeddings import get_embedder
from .text_utils import tokens, stem
from .taxonomy import extract_skills, are_related
from .resume_parser import CandidateProfile
from .logging_setup import get_logger

log = get_logger("retrieval")

try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:  # pragma: no cover
    _HAS_FAISS = False


# boilerplate words of interview questions that carry no matching signal ("Describe a time you...")
_QUERY_STOP = {"describe", "tell", "time", "times", "example", "examples", "give", "share", "situation", "occasion", "think", "happened", "walk",
               "explain", "about", "experience", "you", "your", "me", "us", "can", "would", "please", "had", "faced", "without", "asked"}


def _norm(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


class EvidenceRetriever:
    def __init__(self, profile: CandidateProfile):
        self.profile = profile
        self.items = [e for e in profile.evidence if len(e.text) > 6]
        self.emb = get_embedder()
        texts = [f"{e.heading}. {e.text}" if e.heading and e.heading != e.text else e.text for e in self.items]
        self._bm25 = BM25Okapi([[stem(t) for t in tokens(x)] or ["_"] for x in texts]) if texts else None
        self._vecs = self.emb.encode(texts).astype("float32") if texts else np.zeros((0, 1), dtype="float32")
        self._index = None
        if _HAS_FAISS and len(texts):
            self._index = faiss.IndexFlatIP(self._vecs.shape[1])
            self._index.add(self._vecs)

    def retrieve(self, query: str, k: int = 4, skill: str | None = None, section_bias: dict | None = None, weights: tuple = (0.40, 0.35, 0.25)):
        if not self.items:
            return []
        q_tokens = [stem(t) for t in tokens(query) if t not in _QUERY_STOP] or [stem(t) for t in tokens(query)] or ["_"]
        bm = _norm(self._bm25.get_scores(q_tokens))
        qv = self.emb.encode(query).astype("float32")
        if self._index is not None:
            sims, idx = self._index.search(qv, len(self.items))
            dense = np.zeros(len(self.items)); dense[idx[0]] = sims[0]
        else:
            dense = (self._vecs @ qv.T).ravel()
        dense = _norm(dense)
        q_sk = set(extract_skills(query)) | ({skill} if skill else set())
        boost = np.zeros(len(self.items))
        for i, e in enumerate(self.items):
            if q_sk & set(e.skills):
                boost[i] = 1.0
            elif any(are_related(a, b) for a in q_sk for b in e.skills):
                boost[i] = 0.4
            if section_bias:
                boost[i] += section_bias.get(e.section, 0.0)
        score = weights[0] * bm + weights[1] * dense + weights[2] * np.clip(boost, 0, 1.3)
        order = np.argsort(-score)[:k]
        out = [dict(evidence=self.items[i], score=float(score[i]), bm25=float(bm[i]), dense=float(dense[i]), skill_match=bool(boost[i] >= 1)) for i in order if score[i] > 0.12]
        log.debug("retrieved %d/%d units for query %.60r", len(out), len(self.items), query)
        return out

    def retrieve_reranked(self, query: str, k: int = 4, n_initial: int = 12, qtype: str = "technical", keypoints: list[str] | None = None,
                          skill: str | None = None, section_bias: dict | None = None, weights: tuple = (0.40, 0.35, 0.25)):
        """Initial retrieval (top n_initial) -> semantic reranking -> final k evidence units.  Each result keeps retrieval_score and rerank_score."""
        from .reranker import EvidenceReranker
        if not hasattr(self, "_reranker"):
            self._reranker = EvidenceReranker(self)
        cands = self.retrieve(query, k=n_initial, skill=skill, section_bias=section_bias, weights=weights)
        out = self._reranker.rerank(query, cands, k=k, qtype=qtype, keypoints=keypoints, skill=skill)
        log.debug("reranked %d candidates -> %d", len(cands), len(out))
        return out
