"""Skill-mastery tracking for the ten tracked skills, computed only from real interview performance.

mastery (0-1) starts at a neutral 0.5 and is *not* shown as an assessed level until the skill has been asked at least once.
Each scored answer updates the skills it exercises with a difficulty-weighted exponential update (see adaptive.update_mastery):
strong answers on hard questions raise mastery most; weak answers on easy questions lower it most.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import pandas as pd
from .adaptive_math import update_mastery

TRACKED_SKILLS = ["Python", "SQL", "Statistics", "Data Science", "Machine Learning", "Deep Learning", "NLP", "RAG", "Communication", "Behavioral/HR"]
LEVELS = [(0.80, "Expert"), (0.65, "Advanced"), (0.50, "Intermediate"), (0.35, "Developing"), (0.0, "Beginner")]
PRIOR = 0.5

# question skill (taxonomy name) -> tracked skill
_SKILL_MAP = {
    "python": "Python", "pandas": "Python", "oop": "Python", "data structures": "Python",
    "sql": "SQL", "etl": "SQL",
    "statistics": "Statistics", "a/b testing": "Statistics", "time series": "Statistics",
    "data science": "Data Science", "data cleaning": "Data Science", "feature engineering": "Data Science", "data visualization": "Data Science",
    "eda": "Data Science", "excel": "Data Science", "tableau": "Data Science", "power bi": "Data Science",
    "machine learning": "Machine Learning", "scikit-learn": "Machine Learning", "xgboost": "Machine Learning", "recommendation systems": "Machine Learning",
    "model deployment": "Machine Learning",
    "deep learning": "Deep Learning", "tensorflow": "Deep Learning", "computer vision": "Deep Learning",
    "nlp": "NLP", "llm": "NLP",
    "rag": "RAG",
    "communication": "Communication",
}
_TYPE_MAP = {"hr": "Behavioral/HR", "behavioral": "Behavioral/HR"}


def skills_for_question(question: dict) -> list[str]:
    """Tracked skills a question exercises (may be empty, e.g. a Docker question)."""
    qtype = question.get("type")
    if qtype in _TYPE_MAP:
        return [_TYPE_MAP[qtype]]
    sk = _SKILL_MAP.get(str(question.get("skill", "")).lower())
    return [sk] if sk else []


def level_of(mastery: float, assessed: bool = True) -> str:
    if not assessed:
        return "Not assessed"
    return next(name for thr, name in LEVELS if mastery >= thr)


@dataclass
class SkillState:
    skill: str
    current: float = PRIOR
    previous: float = PRIOR
    scores: list = field(default_factory=list)
    events: list = field(default_factory=list)
    missed: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.scores)


class SkillMasteryTracker:
    def __init__(self, skills: list[str] | None = None):
        self.skills = {s: SkillState(s) for s in (skills or TRACKED_SKILLS)}

    # ------------------------------------------------------------------ update
    def record(self, question: dict, score: float, difficulty_idx: int, components: dict | None = None, missed: list | None = None,
               flagged: int = 0, turn: int | None = None) -> list[dict]:
        """Update every tracked skill the question exercises; returns one change dict per skill (with a plain-language reason)."""
        targets = {s: 1.0 for s in skills_for_question(question)}
        # communication is also exercised by how clearly *every* answer is written
        if components and "clarity" in components and "Communication" not in targets:
            targets["Communication"] = 0.5
        changes = []
        for sk, share in targets.items():
            st = self.skills[sk]
            sc = score if share == 1.0 else float(components["clarity"])
            before = st.current
            # a clarity-only signal moves Communication less than a question about it
            after = before + share * (update_mastery(before, sc / 100.0, difficulty_idx) - before)
            st.previous, st.current = before, after
            st.scores.append(sc)
            if missed and share == 1.0:
                st.missed.extend(missed)
            reason = self._reason(sk, question, sc, difficulty_idx, before, after, missed or [], flagged, share)
            ev = dict(turn=turn, skill=sk, qid=question.get("qid"), qtype=question.get("type"), difficulty_idx=difficulty_idx, score=round(sc, 1),
                      before=round(before, 4), after=round(after, 4), change=round((after - before) * 100, 1), reason=reason)
            st.events.append(ev); changes.append(ev)
        return changes

    @staticmethod
    def _reason(skill, q, score, d_idx, before, after, missed, flagged, share) -> str:
        diff = ["Easy", "Medium", "Hard", "Expert"][d_idx]
        src = "the clarity of your answer" if share < 1.0 else f"a {diff} {q.get('type')} question"
        direction = "rose" if after > before + 1e-9 else "fell" if after < before - 1e-9 else "stayed the same"
        why = f"{skill} mastery {direction} from {before * 100:.0f}% to {after * 100:.0f}% ({(after - before) * 100:+.0f} points): you scored {score:.0f}/100 on {src}"
        if score >= before * 100:
            why += f", above your {before * 100:.0f}% mastery" + (", and harder questions count for more" if d_idx >= 2 else "")
        else:
            why += f", below your {before * 100:.0f}% mastery" + (", and missing an easier question costs more" if d_idx <= 1 else "")
        if missed and share == 1.0:
            why += ". Missed: " + "; ".join(missed[:3])
        if flagged:
            why += f". {flagged} unsupported claim(s) lowered the answer score"
        return why + "."

    # ------------------------------------------------------------------ views
    def trend(self, skill: str) -> str:
        sc = self.skills[skill].scores
        if len(sc) < 2:
            return "Not enough data"
        half = max(1, min(3, len(sc) // 2))
        recent, earlier = sum(sc[-half:]) / half, sum(sc[:-half][-half:]) / len(sc[:-half][-half:])
        d = recent - earlier
        return "Improving" if d >= 5 else "Declining" if d <= -5 else "Stable"

    def explain(self, skill: str) -> str:
        ev = self.skills[skill].events
        return ev[-1]["reason"] if ev else f"{skill} has not been assessed yet."

    def table(self) -> pd.DataFrame:
        rows = []
        for sk, st in self.skills.items():
            assessed = st.n > 0
            rows.append(dict(skill=sk, current_pct=round(st.current * 100, 1), previous_pct=round(st.previous * 100, 1) if assessed else None,
                             change_pts=round((st.current - st.previous) * 100, 1) if assessed else None, questions=st.n,
                             avg_score=round(sum(st.scores) / st.n, 1) if assessed else None, trend=self.trend(sk), level=level_of(st.current, assessed),
                             why=self.explain(sk), recommended_practice=self.recommend(sk)))
        return pd.DataFrame(rows)

    def recommend(self, skill: str) -> str:
        st = self.skills[skill]
        if st.n == 0:
            return f"Answer a {skill} question to get an assessment."
        if st.current >= 0.80:
            return f"Strong. Try Expert-level {skill} questions."
        miss = []
        for m in reversed(st.missed):
            if m not in miss:
                miss.append(m)
        if st.current < 0.50:
            return f"Revise {skill} fundamentals" + (f", especially: {'; '.join(miss[:3])}." if miss else ".")
        return f"Practise Hard {skill} questions" + (f" and cover: {'; '.join(miss[:2])}." if miss else ".")

    # ------------------------------------------------------------------ persistence helpers
    def load_events(self, rows: list[dict]):
        """Rebuild state from stored events (oldest first): 'previous' is the value before the latest update."""
        for r in rows:
            st = self.skills.get(r["skill"])
            if st is None:
                continue
            st.previous, st.current = r["before"], r["after"]
            st.scores.append(r["score"]); st.events.append(r)
