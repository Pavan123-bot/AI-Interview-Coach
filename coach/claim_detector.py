"""Unsupported-claim detection.

Every sentence of an answer is checked against the candidate's resume profile:

1. is it a *personal* claim (first person, past achievements) or general knowledge?
2. verifiable elements are extracted (skills, numbers, years, organisations, credentials)
3. each element is looked up in the profile; a semantic/lexical support score is computed against the
   retrieved evidence; an optional NLI model (``COACH_NLI=1`` + transformers) adds an entailment signal.

Verdicts: supported | partial | unsupported | general (not a personal claim).
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass, field
import numpy as np
from .text_utils import split_sentences, content_stems, normalize
from .taxonomy import extract_skills, are_related, ALIAS_TO_SKILL
from .embeddings import get_embedder, cosine
from .resume_parser import CandidateProfile
from . import config
from .logging_setup import get_logger

log = get_logger("claims")

SUPPORTED, PARTIAL, UNSUPPORTED, GENERAL = "supported", "partial", "unsupported", "general"
LABELS = {SUPPORTED: "Supported", PARTIAL: "Partially Supported", UNSUPPORTED: "Unsupported", GENERAL: "General statement"}

_FIRST = re.compile(r"\b(i|i've|i'm|my|me|we|our|ours|myself|mine)\b", re.I)
_CLAIM_VERBS = re.compile(r"\b(built|developed|designed|implemented|led|managed|created|deployed|improved|reduced|increased|worked|used|achieved|delivered|launched|optimi[sz]ed|automated|trained|analy[sz]ed|completed|earned|won|published|handled|owned|cut|saved|scaled|migrated|mentored)\b", re.I)
_YEARS = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.I)
_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|k\b|x\b)?")
_CRED = re.compile(r"\b(ph\.?d|doctorate|master'?s|mba|m\.?tech|m\.?sc|bachelor'?s|b\.?tech|certified|certification|certificate|award|patent|publication|published|scholarship|hackathon winner|rank(?:ed)?)\b", re.I)
_PROPER = re.compile(r"\b([A-Z][a-zA-Z0-9&]{2,}(?:\s+[A-Z][a-zA-Z0-9&]{2,}){0,3})\b")
_COMMON_CAPS = set("""I The A An In On At For With And But Or As By To Of My Our We This That These Those It Its When While During After Before Then Also However
Python SQL Situation Task Action Result Overall Finally First Second Third Because Since If One Another Each Both Here There Today Tell Describe""".lower().split())

_DISCLAIMER = re.compile(r"\b(have not|haven't|do not have|don't have|never used|no (?:direct |hands-on |real )?experience|not yet|keen to|looking to|want to learn|am learning|still building|plan to|would like to|aspire|is a gap|i am working on)\b", re.I)
_ATTITUDE = re.compile(r"\b(?:i am|i'm|i would be|i feel|i was)\s+(?:\w+\s+){0,2}(?:excited|keen|eager|interested|passionate|motivated|happy|confident|ready|comfortable|glad|thrilled|curious|committed|enthusiastic|open)\b|\bi\s+(?:enjoy|love|like|value|believe|prefer|care)\b", re.I)
_BRACKET = re.compile(r"\[[^\]]*\]")

from .text_utils import stem as _stem
_GENERIC = {_stem(w) for w in """worked work working project projects team teams experience experienced year years use used using skill skills solution solutions help helped
time role roles build built make made part part-of company organisation organization task tasks problem problems approach result results able also well good better new
different various several many multiple within across including include knowledge strong basic advanced hands-on handson practical""".split()}
_ACTION = re.compile(r"\b(?:i|we)\s+(?:\w+\s+)?\w+ed\b|\b(?:led|ran|built|made|took|won|grew|drove|wrote|set up)\b", re.I)

_NLI = {"pipe": None, "tried": False}


def _nli_entail(premise: str, hypothesis: str):
    """Optional entailment probability via a Hugging Face NLI model (needs transformers + model download)."""
    if os.environ.get("COACH_NLI", "1" if config.USE_NLI else "0") != "1":
        return None
    if not _NLI["tried"]:
        _NLI["tried"] = True
        try:  # pragma: no cover - needs network/model
            from transformers import pipeline
            _NLI["pipe"] = pipeline("text-classification", model=config.NLI_MODEL, top_k=None)
        except Exception:
            _NLI["pipe"] = None
    if _NLI["pipe"] is None:
        return None
    try:  # pragma: no cover
        out = _NLI["pipe"]({"text": premise, "text_pair": hypothesis})[0]
        return float({o["label"].lower(): o["score"] for o in out}.get("entailment", 0.0))
    except Exception:
        return None


_SPLIT = re.compile(r"\s*;\s*|,?\s+(?:and|but|while)\s+(?=(?:i\s+|we\s+)?(?:\w+ed|built|led|ran|made|took|won|wrote|set up|managed|used|worked|trained|deployed|achieved|handled|owned|cut|grew|drove|saved)\b)", re.I)


def split_claims(sentence: str) -> list[str]:
    """Split a compound sentence into atomic claims.  A fragment without a subject inherits the first-person subject."""
    parts = [p.strip(" ,.") for p in _SPLIT.split(sentence) if p and p.strip(" ,.")]
    if len(parts) <= 1:
        return [sentence]
    out = []
    for i, p in enumerate(parts):
        if len(p.split()) < 3:
            return [sentence]                      # too fragmentary to split safely
        if i > 0 and not _FIRST.search(p) and re.match(r"^(?:\w+ed|built|led|ran|made|took|won|wrote|set up|managed|used|worked|trained|deployed)\b", p, re.I):
            p = "I " + p
        out.append(p)
    return out


@dataclass
class ClaimResult:
    sentence: str
    verdict: str                     # supported | partial | unsupported | general
    support: float                   # 0..1
    issues: list = field(default_factory=list)
    evidence: list = field(default_factory=list)   # supporting resume lines
    personal: bool = True
    parts: list = field(default_factory=list)      # sub-claims when a compound sentence was split
    nli: float | None = None                       # best entailment probability when an NLI model is active

    @property
    def label(self) -> str:
        return LABELS[self.verdict]

    def explain(self) -> str:
        """Plain-language reason for the label (built only from what the detector found)."""
        if self.verdict == GENERAL:
            return "General statement, not a claim about your own experience, so it is not checked against the resume."
        ev = [getattr(e, "text", str(e)) for e in self.evidence[:1]]
        if self.verdict == SUPPORTED:
            return "Backed by your resume" + (f": \"{ev[0][:140]}\"" if ev else ".") + f" (support {self.support:.0%})."
        if self.verdict == PARTIAL:
            bits = "; ".join(self.issues[:2]) or "only part of the statement matches your resume"
            return f"Part of this statement is backed by your resume, but not all of it: {bits}."
        return "Not backed by your resume: " + ("; ".join(self.issues[:3]) or "no matching evidence found") + "."

    def to_dict(self) -> dict:
        return dict(sentence=self.sentence, verdict=self.verdict, label=self.label, support=round(float(self.support), 3), issues=list(self.issues),
                    evidence=[getattr(e, "text", str(e)) for e in self.evidence[:2]], personal=self.personal, explanation=self.explain(),
                    parts=[dict(sentence=p.sentence, label=p.label, explanation=p.explain()) for p in self.parts])


def _norm_num(n: str) -> str:
    return n.strip().lower().replace(",", "").replace(" ", "")


def _profile_text_lower(profile: CandidateProfile) -> str:
    return profile.raw_text.lower()


def _is_personal(sent: str) -> bool:
    return bool(_FIRST.search(sent)) or bool(re.match(r"^(built|developed|designed|implemented|led|managed|created|deployed|improved|reduced|worked|used)\b", sent.strip(), re.I))


class ClaimDetector:
    def __init__(self, profile: CandidateProfile, retriever=None, sem_threshold: float = 0.30, lex_threshold: float = 0.45):
        from .retriever import EvidenceRetriever
        self.profile = profile
        self.retriever = retriever or EvidenceRetriever(profile)
        self.emb = get_embedder()
        self.sem_t, self.lex_t = sem_threshold, lex_threshold
        self._text = _profile_text_lower(profile)
        self._stems = content_stems(profile.raw_text)
        for sk in profile.skills:                      # canonical names of skills the resume mentions (e.g. resume says "JS")
            self._stems |= content_stems(sk)
        self._ev_stems = [(e, content_stems(e.text)) for e in profile.evidence]

    # ------------------------------------------------------------------ element checks
    def _check_skills(self, sent):
        issues, ok, rel = [], [], []
        for sk in extract_skills(sent):
            if sk in self.profile.skills:
                ok.append(sk)
            elif any(are_related(sk, c) for c in self.profile.skills):
                rel.append(sk)
                issues.append(f"'{sk}' is not on your resume (you list related skills only)")
            else:
                issues.append(f"'{sk}' does not appear anywhere on your resume")
        return ok, rel, issues

    def _check_numbers(self, sent):
        issues = []
        years_claims = {m.group(0) for m in _YEARS.finditer(sent)}
        for m in _YEARS.finditer(sent):
            claimed = float(m.group(1))
            if claimed > max(self.profile.years_experience, 0) + 1.0:
                issues.append(f"claims {claimed:g} years; resume supports about {self.profile.years_experience:g}")
        spans = [m.span() for m in _YEARS.finditer(sent)]
        for m in _NUM.finditer(sent):
            if any(a <= m.start() < b for a, b in spans):
                continue
            n = _norm_num(m.group(0))
            if re.fullmatch(r"(19|20)\d{2}", n):         # a year
                if n not in self._text:
                    issues.append(f"year {n} not on resume")
                continue
            if n in {"1", "2", "3", "one"}:                # small counts are too generic to verify
                continue
            if n not in self.profile.numbers and n not in self._text.replace(",", "").replace(" ", ""):
                issues.append(f"figure '{m.group(0).strip()}' is not on your resume")
            elif not self._number_in_context(n, sent):
                issues.append(f"figure '{m.group(0).strip()}' appears on your resume, but in a different context")
        return issues

    def _number_in_context(self, n: str, sent: str) -> bool:
        """A figure only counts as supported if a resume line containing it shares a meaningful word with the claim."""
        s_stems = {st for st in content_stems(sent) if st not in _GENERIC and not st.isdigit()}
        holders = [(e, es) for e, es in self._ev_stems if n in e.text.lower().replace(",", "").replace(" ", "")]
        if not holders:
            return True                                    # number only occurs in unstructured text: cannot judge, stay lenient
        return any(s_stems & (es - _GENERIC) for _, es in holders)

    def _check_entities(self, sent):
        issues = []
        for m in _PROPER.finditer(sent):
            ent = m.group(1)
            first = ent.split()[0].lower()
            # skip sentence-initial words and known skills / common words
            if m.start() == 0 and len(ent.split()) == 1:
                continue
            if first in _COMMON_CAPS or ent.lower() in ALIAS_TO_SKILL or first in ALIAS_TO_SKILL:
                continue
            if ent.lower() in self._text:
                continue
            words = ent.lower().split()
            if all(w in self._text for w in words):
                continue
            issues.append(f"'{ent}' (organisation / project / tool) is not mentioned on your resume")
        return issues

    def _check_credentials(self, sent):
        issues = []
        for m in _CRED.finditer(sent):
            kw = re.sub(r"[.']", "", m.group(1).lower())
            txt = re.sub(r"[.']", "", self._text)
            variants = {kw, kw.replace("masters", "master"), kw.replace("bachelors", "bachelor")}
            if kw in ("certified", "certification", "certificate"):
                variants = {"certif"}
            if kw.startswith("publish"):
                variants = {"publish", "publication", "paper"}
            if not any(v in txt for v in variants):
                issues.append(f"credential '{m.group(1)}' is not on your resume")
        return issues

    # ------------------------------------------------------------------ semantic support
    def _support_score(self, sent):
        evs = self.retriever.retrieve(sent, k=3)
        if not evs:
            return 0.0, []
        s_stems = content_stems(sent)
        best = 0.0
        lines = []
        for r in evs:
            e = r["evidence"]
            es = content_stems(e.text + " " + e.heading)
            lex = len(s_stems & es) / max(1, len(s_stems))
            sem = float(cosine(self.emb.encode(sent), self.emb.encode(e.text)).ravel()[0])
            sc = 0.55 * lex + 0.45 * min(1.0, sem * 1.6)
            nli = _nli_entail(e.text, sent)
            if nli is not None:
                sc = 0.5 * sc + 0.5 * nli
            if sc > best:
                best = sc
            lines.append((sc, e.text))
        lines.sort(reverse=True)
        return best, [t for _, t in lines[:2]]

    # ------------------------------------------------------------------ public API
    def _check_atomic(self, sent: str) -> ClaimResult:
        sent = _BRACKET.sub(" ", sent).strip()          # [placeholders] are for the candidate to fill, not claims
        sent = re.sub(r"^(situation|task|action|result)\s*:\s*", "", sent, flags=re.I)
        if len(sent) < 3:
            return ClaimResult(sent, "general", 1.0, [], [], personal=False)
        if (_DISCLAIMER.search(sent) or _ATTITUDE.search(sent)) and not _NUM.search(sent):
            # honest statements about a gap or an intention are not claims of experience
            return ClaimResult(sent, "general", 1.0, [], [], personal=False)
        personal = _is_personal(sent) or bool(_YEARS.search(sent) and _FIRST.search(sent))
        # a general statement with no first-person marker is knowledge, not a claim about the candidate
        if not personal:
            cred = self._check_credentials(sent) if re.search(r"\b(i|my)\b", sent, re.I) else []
            return ClaimResult(sent, "general", 1.0, cred, [], personal=False)
        ok_sk, rel_sk, sk_issues = self._check_skills(sent)
        num_issues = self._check_numbers(sent)
        ent_issues = self._check_entities(sent)
        cred_issues = self._check_credentials(sent)
        sup, lines = self._support_score(sent)
        hard = sk_issues + num_issues + ent_issues + cred_issues
        if hard:
            # a fabricated element is a hard failure, unless the only issue is a *related* skill
            only_related = len(hard) == len(sk_issues) and not num_issues and not ent_issues and not cred_issues and len(rel_sk) == len(sk_issues)
            verdict = "partial" if only_related and sup >= self.sem_t else "unsupported"
            return ClaimResult(sent, verdict, min(sup, 0.45), hard, lines)
        # novel-content check: an action claim made mostly of details that appear nowhere on the resume
        stems = content_stems(sent)
        novel = sorted(st for st in stems if st not in self._stems and st not in _GENERIC and len(st) > 3)
        ratio = len(novel) / max(1, len(stems))
        if (_CLAIM_VERBS.search(sent) or _ACTION.search(sent)) and len(stems) >= 3:
            if ratio >= 0.5:
                return ClaimResult(sent, "unsupported", min(sup, 0.35), [f"mostly details not found on your resume ({', '.join(novel[:4])})"], lines)
            if ratio >= 0.38 and sup < 0.6:
                return ClaimResult(sent, "partial", min(sup, 0.5), [f"some details not found on your resume ({', '.join(novel[:3])})"], lines)
        has_verifiable = bool(ok_sk) or bool(_NUM.search(sent))
        if sup >= 0.50 or (has_verifiable and sup >= self.sem_t):
            return ClaimResult(sent, "supported", sup, [], lines)
        if sup >= self.lex_t * 0.55:
            return ClaimResult(sent, "partial", sup, ["could not find strong support for this statement on your resume"], lines)
        if not has_verifiable and not _CLAIM_VERBS.search(sent):
            return ClaimResult(sent, "general", sup, [], lines, personal=False)   # e.g. "I enjoy learning"
        return ClaimResult(sent, "unsupported", sup, ["no matching evidence on your resume"], lines)

    def check_sentence(self, sent: str) -> ClaimResult:
        """Split compound sentences into claims, check each, and combine:
        all supported -> Supported; some supported and some not -> Partially Supported; none supported -> Unsupported."""
        clean = _BRACKET.sub(" ", sent).strip()
        pieces = split_claims(clean)
        if len(pieces) == 1:
            return self._check_atomic(sent)
        subs = [self._check_atomic(p) for p in pieces]
        personal = [r for r in subs if r.personal]
        if not personal:
            return ClaimResult(sent, GENERAL, 1.0, [], [], personal=False, parts=subs)
        good = [r for r in personal if r.verdict == SUPPORTED]
        bad = [r for r in personal if r.verdict == UNSUPPORTED]
        weak = [r for r in personal if r.verdict == PARTIAL]
        issues = [i for r in personal if r.verdict != SUPPORTED for i in r.issues]
        evidence = [e for r in personal for e in r.evidence][:2]
        sup = float(np.mean([r.support for r in personal]))
        if len(good) == len(personal):
            verdict = SUPPORTED
        elif not good and not weak:
            verdict = UNSUPPORTED
        else:
            verdict = PARTIAL
        if verdict == PARTIAL and not good and bad:      # one weak part plus unsupported parts: still partial, never silently dropped
            issues = issues or ["only part of this statement is supported by your resume"]
        return ClaimResult(sent, verdict, sup, issues, evidence, personal=True, parts=subs)

    def check_answer(self, answer: str):
        results = [self.check_sentence(s) for s in split_sentences(normalize(answer))]
        personal = [r for r in results if r.personal]
        supported = sum(r.verdict == "supported" for r in personal)
        partial = sum(r.verdict == "partial" for r in personal)
        flagged = [r for r in results if r.verdict == "unsupported"]
        cov = (supported + 0.5 * partial) / len(personal) if personal else None
        log.debug("claims: personal=%d supported=%d partial=%d unsupported=%d", len(personal), supported, partial, len(flagged))
        return dict(results=results, n_personal=len(personal), n_supported=supported, n_partial=partial, n_flagged=len(flagged),
                    evidence_coverage=cov, flagged=flagged, partial=[r for r in personal if r.verdict == PARTIAL])
