"""Answer coaching: turns an evaluation into the learning material shown after each answer.

Everything is derived from the evaluator output, the question's reference key points / reference answer, and the candidate's resume evidence.
Nothing is hard-coded per answer.  Limits (stated in the UI): the app cannot fact-check arbitrary technical statements; 'incorrect statements'
are (a) personal claims the resume does not support and (b) sentences that appear to negate a reference key point.
"""
from __future__ import annotations
import re
from functools import lru_cache
import pandas as pd
from . import config
from .text_utils import content_stems, split_sentences

_NEG = re.compile(r"\b(not|never|no|cannot|can't|doesn't|does not|isn't|is not|aren't|are not|won't|without)\b", re.I)


@lru_cache(maxsize=1)
def _references() -> dict:
    p = config.DATA_DIR / "reference_answers.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    return dict(zip(df["qid"], df["reference_answer"]))


def with_reference(question: dict) -> dict:
    """The question plus its reference answer when one exists (educational answers written for the technical questions)."""
    ref = _references().get(question.get("qid"))
    return dict(question, reference_answer=ref) if ref and not question.get("reference_answer") else question


def _kps(question: dict) -> list[str]:
    return [p.strip() for p in str(question.get("key_points") or "").split(";") if p.strip()]


def _words(text: str, n: int) -> str:
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]).rstrip(",;:") + "…"


def possible_contradictions(answer: str, key_points: list[str]) -> list[dict]:
    """Sentences that talk about a key point (>= 60% of its content words) but contain a negation the key point does not."""
    out = []
    for s in split_sentences(answer):
        if not _NEG.search(s):
            continue
        ss = content_stems(s)
        for kp in key_points:
            ks = content_stems(kp)
            if len(ks) >= 2 and len(ks & ss) / len(ks) >= 0.6 and not _NEG.search(kp):
                out.append(dict(sentence=s, key_point=kp))
                break
    return out


def build_coaching(question: dict, answer: str, res: dict, ga) -> dict:
    kps = _kps(question)
    qtype = question.get("type", "technical")
    missing = [k[0] for k in res["keypoints"] if not k[1]]
    claims = res["claims"]
    mistakes = []
    for r in claims["results"]:
        if r.personal and r.verdict != "supported":
            mistakes.append(("Not supported by your resume: " if r.verdict == "unsupported" else "Only partly supported by your resume: ") + f"\"{r.sentence}\" — {r.explain()}")
    contr = possible_contradictions(answer, kps)
    for c in contr:
        mistakes.append(f"Possible contradiction of a key point (\"{c['key_point']}\"): \"{c['sentence']}\"")
    if res["components"].get("relevance", 100) < 35:
        mistakes.append("The answer seems only loosely related to the question that was asked.")
    if qtype in ("behavioral", "project"):
        miss_star = [k.capitalize() for k, v in res["star"].items() if not v]
        if miss_star:
            mistakes.append("Missing STAR parts: " + ", ".join(miss_star) + ".")
    if missing:
        mistakes.append(f"{len(missing)} of {len(res['keypoints'])} expected key points were not covered.")
    incorrect = [m for m in mistakes if m.startswith(("Not supported", "Only partly", "Possible contradiction"))]
    ref = question.get("reference_answer")
    base = ref or ga.text
    sentences = split_sentences(base)
    short = _words(" ".join(sentences[:2]) if sentences else base, 50)
    remember = [k[:1].upper() + k[1:] for k in kps[:5]]
    if ga.gaps:
        remember.append("Only claim experience your resume supports; for " + ", ".join(ga.gaps) + " say honestly that you are still building it.")
    if missing:
        follow = f"You did not mention \"{missing[0]}\". How does it apply in this case? Give an example."
    elif kps:
        follow = f"What are the trade-offs or limits when it comes to \"{kps[-1]}\"?"
    else:
        follow = "Can you give a concrete example from your own experience?"
    return dict(mistakes=mistakes, incorrect_statements=incorrect, missing_concepts=missing, short_answer=short, remember=remember, follow_up=follow,
                has_reference=bool(ref))
