"""SQLite-backed interview history for progress tracking across sessions."""
from __future__ import annotations
import contextlib
from pathlib import Path
import json
import sqlite3
import time
import pandas as pd
from .config import HISTORY_DB
from .logging_setup import get_logger

log = get_logger("db")


def _open(path=None):
    p = Path(path or HISTORY_DB)
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.execute("""CREATE TABLE IF NOT EXISTS sessions(id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL, candidate TEXT, job TEXT, fit REAL, readiness REAL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS answers(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, ts REAL, qid TEXT, qtype TEXT, topic TEXT,
                 difficulty TEXT, score REAL, flagged INTEGER, components TEXT, mastery_after REAL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS mastery_events(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, ts REAL, skill TEXT, qid TEXT, qtype TEXT,
                 difficulty_idx INTEGER, score REAL, before REAL, after REAL, change REAL, reason TEXT)""")
    _add_columns(c, "sessions", {"config": "TEXT", "ended": "REAL", "role": "TEXT", "mode": "TEXT", "difficulty_cfg": "TEXT", "n_questions": "INTEGER",
                                 "questions_completed": "INTEGER", "avg_score": "REAL", "final_difficulty": "TEXT", "skills_practiced": "TEXT"})
    _add_columns(c, "answers", {"question": "TEXT", "answer": "TEXT", "evaluation": "TEXT", "role": "TEXT", "mode": "TEXT", "skill": "TEXT", "input_mode": "TEXT",
                                "level_before": "TEXT", "level_after": "TEXT", "level_reason": "TEXT",
                                "s_overall": "REAL", "s_technical": "REAL", "s_relevance": "REAL", "s_completeness": "REAL", "s_communication": "REAL",
                                "s_resume_alignment": "REAL", "s_evidence_grounding": "REAL", "n_supported": "INTEGER", "n_partial": "INTEGER", "n_unsupported": "INTEGER",
                                "strengths": "TEXT", "weaknesses": "TEXT", "missing_concepts": "TEXT", "suggestions": "TEXT", "improved_answer": "TEXT",
                                "skill_prev": "REAL", "skill_cur": "REAL", "skill_change": "REAL"})
    c.execute("""CREATE TABLE IF NOT EXISTS evidence(id INTEGER PRIMARY KEY AUTOINCREMENT, response_id INTEGER REFERENCES answers(id), rank INTEGER, section TEXT, page INTEGER,
                 text TEXT, retrieval_score REAL, rerank_score REAL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS claims(id INTEGER PRIMARY KEY AUTOINCREMENT, response_id INTEGER REFERENCES answers(id), claim TEXT, status TEXT, explanation TEXT, personal INTEGER)""")
    c.execute("CREATE INDEX IF NOT EXISTS ix_answers_session ON answers(session_id)")
    c.execute("CREATE INDEX IF NOT EXISTS ix_evidence_resp ON evidence(response_id)")
    c.execute("CREATE INDEX IF NOT EXISTS ix_claims_resp ON claims(response_id)")
    _backfill(c)
    return c


def _add_columns(c, table: str, cols: dict):
    have = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
    for name, typ in cols.items():
        if name not in have:
            c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")        # lightweight migration for databases made by older versions


def _store_detail(c, answer_id: int, det: dict, mastery: dict | None = None) -> None:
    """Fill the scalar score/feedback columns and the normalised evidence + claims tables from one evaluation (all values come from the evaluation itself)."""
    d, fb, co, cl = det.get("dimensions", {}), det.get("feedback", {}), det.get("coaching", {}) or {}, det.get("claims", {})
    miss = co.get("missing_concepts", [k["point"] for k in det.get("keypoints", []) if not k["hit"]])
    c.execute("""UPDATE answers SET s_overall=?, s_technical=?, s_relevance=?, s_completeness=?, s_communication=?, s_resume_alignment=?, s_evidence_grounding=?,
                 n_supported=?, n_partial=?, n_unsupported=?, strengths=?, weaknesses=?, missing_concepts=?, suggestions=?, improved_answer=?, skill=COALESCE(skill,?), input_mode=COALESCE(?,input_mode)
                 WHERE id=?""",
              (det.get("score"), d.get("technical"), d.get("relevance"), d.get("completeness"), d.get("communication"), d.get("resume_alignment"), d.get("evidence_grounding"),
               cl.get("n_supported"), cl.get("n_partial"), cl.get("n_unsupported"), json.dumps(fb.get("strengths", [])), json.dumps(fb.get("improvements", [])), json.dumps(miss),
               json.dumps(fb.get("improvements", [])), det.get("improved_answer"), det.get("skill"), det.get("input_mode"), answer_id))
    if not c.execute("SELECT 1 FROM evidence WHERE response_id=? LIMIT 1", (answer_id,)).fetchone():
        for i, ev in enumerate(det.get("evidence", []), 1):
            c.execute("INSERT INTO evidence(response_id,rank,section,page,text,retrieval_score,rerank_score) VALUES(?,?,?,?,?,?,?)",
                      (answer_id, ev.get("rank", i), ev.get("section"), ev.get("page"), ev.get("text"), ev.get("retrieval_score"), ev.get("rerank_score")))
    if not c.execute("SELECT 1 FROM claims WHERE response_id=? LIMIT 1", (answer_id,)).fetchone():
        for it in cl.get("items", []):
            c.execute("INSERT INTO claims(response_id,claim,status,explanation,personal) VALUES(?,?,?,?,?)",
                      (answer_id, it["sentence"], it["verdict"], it.get("explanation"), int(bool(it.get("personal")))))


def _backfill(c) -> None:
    """Databases written by earlier versions: derive the new columns from the stored evaluation JSON (nothing is invented; unknown fields stay NULL)."""
    rows = c.execute("SELECT id, evaluation, session_id FROM answers WHERE evaluation IS NOT NULL AND s_overall IS NULL").fetchall()
    for aid, ev, sid in rows:
        try:
            _store_detail(c, aid, json.loads(ev))
            cfg = c.execute("SELECT config FROM sessions WHERE id=?", (sid,)).fetchone()
            cfg = json.loads(cfg[0]) if cfg and cfg[0] else {}
            c.execute("UPDATE answers SET role=COALESCE(role,?), mode=COALESCE(mode,?) WHERE id=?", (cfg.get("role"), cfg.get("mode"), aid))
        except Exception:
            log.exception("db: backfill failed for answer %s", aid)
    if rows:
        log.info("db: backfilled %d answers", len(rows))
    for (sid,) in c.execute("SELECT id FROM sessions WHERE questions_completed IS NULL").fetchall():
        _refresh_session(c, sid)
        cfg = c.execute("SELECT config FROM sessions WHERE id=?", (sid,)).fetchone()
        cfg = json.loads(cfg[0]) if cfg and cfg[0] else {}
        c.execute("UPDATE sessions SET role=COALESCE(role,?), mode=COALESCE(mode,?), difficulty_cfg=COALESCE(difficulty_cfg,?), n_questions=COALESCE(n_questions,?) WHERE id=?",
                  (cfg.get("role"), cfg.get("mode"), cfg.get("difficulty"), cfg.get("n_questions"), sid))


def _refresh_session(c, sid: int) -> None:
    n, avg = c.execute("SELECT COUNT(*), AVG(score) FROM answers WHERE session_id=?", (sid,)).fetchone()
    last = c.execute("SELECT difficulty, level_after FROM answers WHERE session_id=? ORDER BY id DESC LIMIT 1", (sid,)).fetchone()
    skills = [r[0] for r in c.execute("SELECT DISTINCT topic FROM answers WHERE session_id=? AND topic IS NOT NULL ORDER BY topic", (sid,))]
    c.execute("UPDATE sessions SET questions_completed=?, avg_score=?, final_difficulty=?, skills_practiced=? WHERE id=?",
              (n, avg, (last[1] or last[0]) if last else None, json.dumps(skills), sid))


@contextlib.contextmanager
def _conn(path=None):
    """Commit on success, roll back on error, always close (sqlite3's own context manager does not close)."""
    c = _open(path)
    try:
        with c:
            yield c
    finally:
        c.close()


def new_session(candidate: str, job: str, fit: float | None, path=None, config: dict | None = None) -> int:
    """config = the interview configuration (role, mode, difficulty, number of questions) stored with the session."""
    with _conn(path) as c:
        cfg = config or {}
        cur = c.execute("INSERT INTO sessions(started,candidate,job,fit,readiness,config,role,mode,difficulty_cfg,n_questions,questions_completed,avg_score) VALUES(?,?,?,?,NULL,?,?,?,?,?,0,NULL)",
                        (time.time(), candidate, job, fit, json.dumps(cfg), cfg.get("role"), cfg.get("mode"), cfg.get("difficulty"), cfg.get("n_questions")))
        log.info("db: new session %s for %s", cur.lastrowid, job)
        return cur.lastrowid


def log_answer(session_id: int, rec: dict, path=None, detail: dict | None = None, context: dict | None = None) -> int:
    """detail = Context.evaluate_full(...) output; stored so the Answer Evaluation page can show the question, answer, evidence and claims later."""
    with _conn(path) as c:
        cur = c.execute("INSERT INTO answers(session_id,ts,qid,qtype,topic,difficulty,score,flagged,components,mastery_after,question,answer,evaluation) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (session_id, time.time(), rec["qid"], rec["type"], rec["topic"], rec["difficulty"], rec["score"], rec["flagged"],
                   json.dumps(rec.get("components", {})), rec["mastery_after"], (detail or {}).get("question"), (detail or {}).get("answer"),
                   json.dumps(detail) if detail else None))
        answer_id = cur.lastrowid
        ctx = context or {}
        own = next((e for e in rec.get("skill_changes", []) if e["skill"] == rec["topic"]), None) or (rec.get("skill_changes") or [None])[0]
        c.execute("UPDATE answers SET skill=?, role=?, mode=?, level_before=?, level_after=?, level_reason=?, skill_prev=?, skill_cur=?, skill_change=? WHERE id=?",
                  (own["skill"] if own else rec["topic"], ctx.get("role"), ctx.get("mode"), rec.get("level_before"), rec.get("level_after"), ctx.get("level_reason"),
                   own["before"] if own else None, own["after"] if own else None, own["change"] if own else None, answer_id))
        if detail:
            _store_detail(c, answer_id, detail)
        _refresh_session(c, session_id)
        for ev in rec.get("skill_changes", []):
            c.execute("INSERT INTO mastery_events(session_id,ts,skill,qid,qtype,difficulty_idx,score,before,after,change,reason) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                      (session_id, time.time(), ev["skill"], ev["qid"], ev["qtype"], ev["difficulty_idx"], ev["score"], ev["before"], ev["after"], ev["change"], ev["reason"]))
        log.info("db: logged answer qid=%s score=%.1f session=%s", rec["qid"], rec["score"], session_id)
        return answer_id


def close_session(session_id: int, readiness: float | None, path=None):
    with _conn(path) as c:
        c.execute("UPDATE sessions SET readiness=?, ended=? WHERE id=?", (readiness, time.time(), session_id))
        _refresh_session(c, session_id)


def sessions(path=None) -> pd.DataFrame:
    with _conn(path) as c:
        df = pd.read_sql_query("SELECT s.*, (SELECT COUNT(*) FROM answers a WHERE a.session_id=s.id) AS n_answers, "
                               "(SELECT AVG(score) FROM answers a WHERE a.session_id=s.id) AS avg_live FROM sessions s ORDER BY s.id", c)
    df = df.drop(columns=["avg_score"]).rename(columns={"avg_live": "avg_score"})      # always the live average of the saved answers
    if len(df):
        df["started"] = pd.to_datetime(df["started"], unit="s")
    return df


def answers(path=None, session_id: int | None = None) -> pd.DataFrame:
    with _conn(path) as c:
        q = "SELECT * FROM answers" + (" WHERE session_id=?" if session_id else "") + " ORDER BY id"
        return pd.read_sql_query(q, c, params=(session_id,) if session_id else ())


def topic_progress(path=None) -> pd.DataFrame:
    """Per-topic average score by session: shows improvement and persistent weaknesses."""
    a = answers(path)
    if a.empty:
        return a
    return a.groupby(["topic", "session_id"]).agg(avg_score=("score", "mean"), n=("score", "size")).reset_index()


def mastery_events(path=None) -> pd.DataFrame:
    with _conn(path) as c:
        return pd.read_sql_query("SELECT * FROM mastery_events ORDER BY id", c)


def load_mastery_tracker(path=None):
    """SkillMasteryTracker rebuilt from every stored session, so 'previous' vs 'current' carries across sessions."""
    from .mastery import SkillMasteryTracker
    t = SkillMasteryTracker()
    ev = mastery_events(path)
    t.load_events(ev.to_dict("records"))
    log.info("db: loaded %d mastery events", len(ev))
    return t


def answer_detail(answer_id: int, path=None) -> dict | None:
    """The stored full evaluation of one answer (None for answers saved before details were stored)."""
    with _conn(path) as c:
        row = c.execute("SELECT evaluation FROM answers WHERE id=?", (answer_id,)).fetchone()
    return json.loads(row[0]) if row and row[0] else None


def session_config(session_id: int, path=None) -> dict:
    with _conn(path) as c:
        row = c.execute("SELECT config FROM sessions WHERE id=?", (session_id,)).fetchone()
    return json.loads(row[0]) if row and row[0] else {}


def clear_history(path=None) -> None:
    """Delete every stored session, answer and mastery event (used by the Settings page, after confirmation)."""
    with _conn(path) as c:
        for t in ("evidence", "claims", "mastery_events", "answers", "sessions"):
            c.execute(f"DELETE FROM {t}")
    log.warning("db: history cleared")
