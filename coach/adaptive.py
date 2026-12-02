"""Adaptive interview engine + skill mastery estimation."""
from __future__ import annotations
import random
from dataclasses import dataclass, field
import pandas as pd
from .adaptive_math import update_mastery  # noqa: F401  (re-exported for existing imports)
from .config import DIFFICULTY_LEVELS, MODE_TYPES
from .mastery import SkillMasteryTracker
from .question_selector import score_candidates, pick_best, topic_of as _topic_of
from .logging_setup import get_logger

log = get_logger("adaptive")

LEVEL_IDX = {n: i for i, n in enumerate(DIFFICULTY_LEVELS)}
TYPE_CYCLE = ["technical", "scenario", "project", "technical", "behavioral", "scenario", "hr"]   # used for Mixed mode


def next_level(level: int, score: float, streak_hi: int) -> tuple[int, int]:
    """Return (new_level, new_streak). >=75 -> up; two consecutive >=65 -> up; <45 -> down."""
    if score >= 75:
        return min(3, level + 1), 0
    if score >= 65:
        streak_hi += 1
        if streak_hi >= 2:
            return min(3, level + 1), 0
        return level, streak_hi
    if score < 45:
        return max(0, level - 1), 0
    return level, 0


@dataclass
class AdaptiveSession:
    bank: pd.DataFrame
    job_weights: dict = field(default_factory=dict)
    candidate_skills: dict = field(default_factory=dict)
    start_level: int = 1
    seed: int = 0
    level: int = 1
    mastery: dict = field(default_factory=dict)       # topic -> float
    attempts: dict = field(default_factory=dict)      # topic -> n
    asked: list = field(default_factory=list)         # qids
    history: list = field(default_factory=list)       # dicts
    streak_hi: int = 0
    remedial: str | None = None                       # topic to revisit with an easier question
    turn: int = 0
    skills: SkillMasteryTracker = field(default_factory=SkillMasteryTracker)   # the ten tracked skills (Python, SQL, ... Behavioral/HR)
    lock_level: bool = False                          # True when the user fixed one difficulty (no adaptation of the level)
    last_reason: str = ""                             # why the most recent question was chosen (built from real session state)
    mode: str = "Mixed"                               # Technical | HR | Behavioral | Project | Scenario | Mixed
    role: str | None = None                           # target role (see roles.py)

    def __post_init__(self):
        self.level = self.start_level
        self.rnd = random.Random(self.seed)
        # prior mastery: skills the candidate demonstrates start higher, missing job skills lower
        for sk, w in self.job_weights.items():
            self.mastery[sk] = 0.6 if sk in self.candidate_skills else 0.35

    def topic_of(self, row) -> str:
        return _topic_of(row)

    def _pool(self):
        b = self.bank[~self.bank["qid"].isin(self.asked) & self.bank["type"].isin(MODE_TYPES[self.mode])]
        if self.job_weights or self.candidate_skills:
            relevant = set(self.job_weights) | set(self.candidate_skills)
            skilled = b[b["type"].isin(["technical", "scenario"])]
            b = pd.concat([skilled[skilled["skill"].isin(relevant)], b[~b["type"].isin(["technical", "scenario"])]])
        return b

    def next_question(self):
        q = self._next_question()
        if q is not None:
            self.last_reason = self._explain(q)
        return q

    def _explain(self, q) -> str:
        """Plain-language reason for the chosen question, from the actual session state (never invented)."""
        topic = self.topic_of(q)
        parts = []
        h = self.history
        if not h:
            parts.append(f"First question: starting at {self.level_name} difficulty" + (" (fixed by your setup)" if self.lock_level else " (from your setup / experience)") + f", {q['type']} category for {self.mode} mode")
        else:
            last = h[-1]
            recent = [x["score"] for x in h[-3:]]
            avg = sum(recent) / len(recent) / 10
            if self._explain_remedial:
                parts.append(f"Follow-up on {topic}: your last answer on it scored {self._explain_remedial / 10:.1f}/10 (below 4.5), so this question is one level easier")
            elif self.lock_level:
                parts.append(f"Difficulty stays at {self.level_name} as you fixed it in the setup")
            elif last["level_after"] != last["level_before"]:
                up = DIFFICULTY_LEVELS.index(last["level_after"]) > DIFFICULTY_LEVELS.index(last["level_before"])
                parts.append(f"Difficulty {'increased' if up else 'decreased'} to {last['level_after']} because your last answer scored {last['score'] / 10:.1f}/10 "
                             f"(last {len(recent)} answer(s) averaged {avg:.1f}/10)")
            else:
                parts.append(f"Difficulty kept at {self.level_name}: your last answer scored {last['score'] / 10:.1f}/10 (last {len(recent)} averaged {avg:.1f}/10)")
            parts.append(f"{q['type']} category")
        m = self.mastery.get(topic)
        if m is not None and self.attempts.get(topic, 0):
            parts.append(f"{topic} mastery is {m * 100:.0f}% after {self.attempts[topic]} answer(s)")
        else:
            parts.append(f"{topic} has not been practised yet")
        jw = self.job_weights.get(q.get("skill"), 0)
        if jw:
            parts.append(f"the job description weights this skill {jw:.1f}")
        elif q.get("skill") in self.candidate_skills:
            parts.append("it is a skill on your resume")
        if self.role:
            from .roles import role_weight
            rw = role_weight(self.role, q.get("skill"))
            if rw:
                parts.append(f"relevant to {self.role} (weight {rw:.1f})")
        return "; ".join(parts) + "."

    _explain_remedial: float = 0.0

    def _next_question(self):
        pool = self._pool()
        if pool.empty:
            return None
        self.turn += 1
        self._explain_remedial = 0.0
        cycle = TYPE_CYCLE if self.mode == "Mixed" else MODE_TYPES[self.mode]
        want_type = cycle[(self.turn - 1) % len(cycle)]
        target = self.level
        if self.remedial:
            self._explain_remedial = self.history[-1]["score"] if self.history else 0.0
            cand = pool[(pool["skill"] == self.remedial) | (pool.apply(self.topic_of, axis=1) == self.remedial)]
            if not cand.empty:
                target = max(0, self.level - 1)
                self.remedial = None
                return self._pick(cand, target)
            self.remedial = None
        sub = pool[pool["type"] == want_type]
        if sub.empty:
            sub = pool
        return self._pick(sub, target, prioritise=want_type == "technical")

    def _pick(self, df, target, prioritise=False):
        """Nearest difficulty first, then the selector's priority (role, job, candidate skills, weak topics). Deterministic."""
        df = df.copy()
        df["dist"] = (df["difficulty"].map(LEVEL_IDX) - target).abs()
        near = df[df["dist"] <= df["dist"].min()]
        scored = score_candidates(near, role=self.role, target_level=target, candidate_skills=self.candidate_skills,
                                  job_weights=self.job_weights, mastery={t: self.mastery[t] for t in self.mastery})
        # topics never practised get a small novelty bonus so the session spreads across skills
        scored["priority"] += [0.05 if self.attempts.get(self.topic_of(r), 0) == 0 else 0.0 for _, r in scored.iterrows()]
        return pick_best(scored, seed=self.seed)

    def record(self, question: dict, score: float, flagged: int = 0, components: dict | None = None, missed: list | None = None):
        topic = self.topic_of(question)
        d_idx = LEVEL_IDX[question["difficulty"]]
        before = self.mastery.get(topic, 0.5)
        after = update_mastery(before, score / 100.0, d_idx)
        self.mastery[topic] = after
        self.attempts[topic] = self.attempts.get(topic, 0) + 1
        self.asked.append(question["qid"])
        old = self.level
        self.level, self.streak_hi = next_level(self.level, score, self.streak_hi)
        if self.lock_level:
            self.level = old
        if score < 45:
            self.remedial = topic
        self.history.append(dict(turn=len(self.history) + 1, qid=question["qid"], type=question["type"], topic=topic, difficulty=question["difficulty"],
                                 score=score, flagged=flagged, mastery_before=round(before, 3), mastery_after=round(after, 3),
                                 level_before=DIFFICULTY_LEVELS[old], level_after=DIFFICULTY_LEVELS[self.level], components=components or {}))
        log.info("adaptive: topic=%s score=%.0f level %s->%s mastery %.2f->%.2f", topic, score, DIFFICULTY_LEVELS[old], DIFFICULTY_LEVELS[self.level], before, after)
        self.history[-1]["skill_changes"] = self.skills.record(question, score, d_idx, components=components, missed=missed, flagged=flagged, turn=len(self.history))
        return self.history[-1]

    @property
    def level_name(self):
        return DIFFICULTY_LEVELS[self.level]

    def mastery_table(self) -> pd.DataFrame:
        rows = []
        for t, m in self.mastery.items():
            rows.append(dict(topic=t, mastery=round(m * 100, 1), attempts=self.attempts.get(t, 0),
                             status="Strong" if m >= 0.70 else "Moderate" if m >= 0.50 else "Weak", job_weight=self.job_weights.get(t, 0)))
        return pd.DataFrame(rows).sort_values(["mastery"]).reset_index(drop=True) if rows else pd.DataFrame(columns=["topic", "mastery", "attempts", "status", "job_weight"])
