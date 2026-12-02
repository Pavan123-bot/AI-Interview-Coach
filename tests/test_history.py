"""Persistence and history: saved responses, sessions, migration, comparison, trends, weaknesses, restart survival."""
import json, os, sqlite3, subprocess, sys, textwrap
from pathlib import Path
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]
from coach import history, tracker
from coach.pipeline import build_context, load_question_bank

RESUME = (ROOT / "sample" / "sample_resume_data_scientist.txt").read_text()
JD = (ROOT / "sample" / "sample_job_data_scientist.txt").read_text()
GOOD = "A decision tree splits data on features to reduce impurity, and a random forest averages many trees to reduce variance and overfitting."
BAD = "I am not sure, I like many things."


@pytest.fixture(scope="module")
def ctx():
    return build_context(RESUME, JD)


def run_session(ctx, db, answers, mode="Technical", role="Data Scientist", seed=0, difficulty=None):
    """Same sequence as app/ui/state.submit_answer: evaluate -> adaptive record -> save."""
    cfg = dict(role=role, mode=mode, difficulty=difficulty or "Adaptive", n_questions=len(answers))
    sess = ctx.new_session(load_question_bank(), seed=seed, mode=mode, role=role)
    sid = tracker.new_session("T", "J", 60.0, path=db, config=cfg)
    ids = []
    for a in answers:
        q = sess.next_question()
        det = ctx.evaluate_full(q, a)
        rec = sess.record(q, det["score"], flagged=det["claims"]["n_unsupported"], components=det["components"], missed=[k["point"] for k in det["keypoints"] if not k["hit"]])
        ids.append(tracker.log_answer(sid, rec, path=db, detail=det, context=dict(role=role, mode=mode, level_reason="test reason")))
    tracker.close_session(sid, 55.0, path=db)
    return sid, ids


def test_every_required_field_is_saved(ctx, tmp_path):
    db = tmp_path / "h.sqlite"
    sid, ids = run_session(ctx, db, [GOOD, "I led a team of 40 engineers at Google. " + GOOD])
    r = history.response(ids[1], db)
    for k in ("session_id", "qid", "question", "qtype", "role", "mode", "difficulty", "skill", "answer", "ts", "score", "s_technical", "s_relevance", "s_completeness", "s_communication",
              "s_resume_alignment", "s_evidence_grounding", "n_supported", "n_partial", "n_unsupported", "improved_answer", "level_before", "level_after", "level_reason"):
        assert r[k] is not None, k
    assert r["role"] == "Data Scientist" and r["mode"] == "Technical" and r["level_reason"] == "test reason"
    assert r["strengths"] is not None and isinstance(r["missing_concepts"], list) and isinstance(r["suggestions"], list)
    assert r["evidence"] and all(e["text"] and e["section"] and e["page"] is not None and e["retrieval_score"] is not None and e["rerank_score"] is not None for e in r["evidence"])
    assert r["claims"] and {c["label"] for c in r["claims"]} <= {"supported", "partial", "unsupported", "general"}
    assert r["n_unsupported"] + r["n_partial"] >= 1       # the fabricated Google claim was recorded
    assert r["skill_prev"] is not None and r["skill_cur"] is not None and abs(r["skill_change"] - (r["skill_cur"] - r["skill_prev"]) * 100) < 0.1
    # stored scores equal the evaluation that produced them
    det = tracker.answer_detail(ids[1], db)
    assert r["s_overall"] == det["score"] and r["s_technical"] == det["dimensions"]["technical"]


def test_session_record_and_linking(ctx, tmp_path):
    db = tmp_path / "h.sqlite"
    sid, ids = run_session(ctx, db, [GOOD, BAD, GOOD])
    s = history.session_list(db).iloc[0]
    assert s["id"] == sid and s["questions_completed"] == 3 and s["role"] == "Data Scientist" and s["mode"] == "Technical" and s["n_questions"] == 3
    assert s["readiness"] == 55.0 and s["final_difficulty"] in ("Easy", "Medium", "Hard", "Expert") and pd.notna(s["ended"])
    assert abs(s["avg_score"] - tracker.answers(db)["score"].mean()) < 1e-9 and s["skills"]
    assert set(tracker.answers(db, session_id=sid)["id"]) == set(ids)
    assert len(history.difficulty_path(sid, db)) == 3


def test_session_saved_even_if_never_ended(ctx, tmp_path):
    db = tmp_path / "h.sqlite"
    sess = ctx.new_session(load_question_bank(), seed=0, mode="Technical")
    sid = tracker.new_session("T", "J", 1.0, path=db, config=dict(role="Data Scientist", mode="Technical", difficulty="Adaptive", n_questions=5))
    q = sess.next_question(); det = ctx.evaluate_full(q, GOOD)
    tracker.log_answer(sid, sess.record(q, det["score"], components=det["components"]), path=db, detail=det)
    s = history.session_list(db).iloc[0]
    assert s["questions_completed"] == 1 and pd.isna(s["ended"])          # browser closed mid-interview: answers are still there


def test_compare_sessions_and_skills(ctx, tmp_path):
    db = tmp_path / "h.sqlite"
    s1, _ = run_session(ctx, db, [BAD, BAD, BAD], seed=1)
    s2, _ = run_session(ctx, db, [GOOD, GOOD, GOOD], seed=2)
    cmp = {r["metric"]: r for r in history.compare_sessions(s1, s2, db)}
    assert set(cmp) == {"Overall Score", "Technical", "Relevance", "Completeness", "Communication", "Resume Alignment", "Evidence Grounding"}
    o = cmp["Overall Score"]
    a = tracker.answers(db)
    assert abs(o["previous"] - a[a.session_id == s1]["score"].mean()) < 1e-9 and abs(o["change"] - (o["current"] - o["previous"])) < 1e-9
    assert o["change"] > 0 and o["status"] == "up"
    back = {r["metric"]: r for r in history.compare_sessions(s2, s1, db)}
    assert back["Overall Score"]["status"] == "down"
    sc = history.skill_compare(s1, s2, db)
    assert len(sc["rows"]) == 10                                         # every tracked skill is listed (the requirement changed from "assessed skills only")
    assessed = [r for r in sc["rows"] if r["current"] is not None]
    assert assessed and all(r["level"] == "Not assessed" for r in sc["rows"] if r["current"] is None)
    ev = tracker.mastery_events(db)
    r0 = assessed[0]
    assert abs(r0["current"] - ev[(ev.skill == r0["skill"]) & (ev.session_id <= s2)]["after"].iloc[-1] * 100) < 1e-6
    assert sc["best"] is None or sc["best"]["change"] == max(r["change"] for r in sc["rows"] if r["change"] is not None)
    meta = {m["metric"]: m for m in history.compare_meta(s1, s2, db)}
    assert set(meta) == {"Readiness", "Questions completed", "Final difficulty"} and meta["Questions completed"]["previous"] == 3 and meta["Readiness"]["previous"] == 55.0
    mt = history.mastery_trend(db)
    assert set(mt["session_id"]) == {s1, s2} and mt["mastery"].between(0, 100).all()
    assert history.trend(db)["Readiness"].tolist() == [55.0, 55.0]


def test_identical_sessions_show_no_major_change(ctx, tmp_path):
    db = tmp_path / "h.sqlite"
    s1, _ = run_session(ctx, db, [GOOD, GOOD], seed=3)
    s2, _ = run_session(ctx, db, [GOOD, GOOD], seed=3)
    assert {r["status"] for r in history.compare_sessions(s1, s2, db) if r["status"] != "n/a"} == {"same"}


def test_trend_filters_weaknesses_and_dashboard(ctx, tmp_path):
    db = tmp_path / "h.sqlite"
    assert history.session_list(db).empty and history.trend(db).empty and history.weaknesses(db) == [] and history.dashboard_deltas(db) is None
    for i in range(3):
        run_session(ctx, db, [BAD, BAD, BAD], seed=i)
    t = history.trend(db)
    assert len(t) == 3 and t["overall"].between(0, 100).all()
    a = tracker.answers(db)
    q = history.question_history(db, role="Data Scientist")
    assert len(q) == len(a) == 9
    assert history.question_history(db, score_range=(0, 1000)).shape[0] == 9 and history.question_history(db, role="Nobody").empty
    first_q = a["question"].iloc[0]
    assert len(history.question_history(db, text=first_q[:15])) >= 1
    w = history.weaknesses(db)
    assert w and all(x["text"] for x in w)
    assert any(x["kind"] in ("skill", "dimension") for x in w)
    d = history.dashboard_deltas(db)
    assert d["n_sessions"] == 3 and d["previous"] is not None and d["n_answers"] == 9
    for x in w:                                                              # every claim is backed by the stored numbers
        if x["kind"] == "skill":
            name = x["key"]
            sub = a[a["skill"].fillna(a["topic"]).map(lambda s: history.disp(s)) == name]
            assert f"{sub['score'].mean():.0f}/100" in x["text"]


def test_viewing_history_does_not_modify_records(ctx, tmp_path):
    db = tmp_path / "h.sqlite"
    sid, ids = run_session(ctx, db, [GOOD, BAD])
    def snap():
        c = sqlite3.connect(db)
        try:
            return [list(c.execute(f"SELECT * FROM {t} ORDER BY 1")) for t in ("sessions", "answers", "evidence", "claims", "mastery_events")]
        finally:
            c.close()
    before = snap()
    history.session_list(db); history.response(ids[0], db); history.trend(db); history.weaknesses(db); history.compare_sessions(sid, sid, db); history.question_history(db)
    assert snap() == before


def test_migration_keeps_old_data_and_backfills(tmp_path):
    db = tmp_path / "old.sqlite"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE sessions(id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL, candidate TEXT, job TEXT, fit REAL, readiness REAL)")
    c.execute("CREATE TABLE answers(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, ts REAL, qid TEXT, qtype TEXT, topic TEXT, difficulty TEXT, score REAL, flagged INTEGER, components TEXT, mastery_after REAL)")
    c.execute("CREATE TABLE mastery_events(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, ts REAL, skill TEXT, qid TEXT, qtype TEXT, difficulty_idx INTEGER, score REAL, before REAL, after REAL, change REAL, reason TEXT)")
    c.execute("INSERT INTO sessions(started,candidate,job,fit,readiness) VALUES(1700000000,'Old','Job',50,70)")
    c.execute("INSERT INTO answers(session_id,ts,qid,qtype,topic,difficulty,score,flagged,components,mastery_after) VALUES(1,1700000100,'Q001','technical','python','Easy',72.5,0,'{}',0.6)")
    c.commit(); c.close()
    a = tracker.answers(db)                                   # opening migrates
    assert len(a) == 1 and a["score"].iloc[0] == 72.5 and "s_overall" in a and "level_reason" in a
    s = history.session_list(db)
    assert len(s) == 1 and s["questions_completed"].iloc[0] == 1 and s["readiness"].iloc[0] == 70
    r = history.response(1, db)
    assert r["level_reason"] is None and r["evidence"] == []   # unknown values stay empty, never invented
    tracker.new_session("New", "J", 1.0, path=db, config=dict(role="ML Engineer", mode="Mixed", difficulty="Hard", n_questions=5))
    assert len(tracker.sessions(db)) == 2


def test_restart_survival_in_separate_processes(tmp_path):
    """Process 1 completes an interview and exits; process 2 (a 'restarted app') still sees session, response, evidence, claims and can render the history page."""
    db = tmp_path / "persist.sqlite"
    env = dict(os.environ, COACH_DB_PATH=str(db), PYTHONPATH=f"{ROOT}:{ROOT / 'app'}")
    write = textwrap.dedent(f'''
        import sys; sys.path[:0] = [r"{ROOT}", r"{ROOT / 'tests'}"]
        from test_history import run_session, GOOD, RESUME, JD
        from coach.pipeline import build_context
        sid, ids = run_session(build_context(RESUME, JD), None, [GOOD, "I led a team of 40 engineers at Google. " + GOOD])
        print("WROTE", sid, ids)''')
    p1 = subprocess.run([sys.executable, "-c", write], env=env, capture_output=True, text=True, timeout=300)
    assert "WROTE 1 [1, 2]" in p1.stdout, p1.stderr[-800:]
    read = textwrap.dedent(f'''
        from coach import history, tracker
        s = history.session_list()
        r = history.response(2)
        print("READ", len(s), int(s.iloc[0]["questions_completed"]), len(r["evidence"]), len(r["claims"]), r["answer"][:20], tracker.answer_detail(2)["coaching"]["follow_up"][:10])''')
    p2 = subprocess.run([sys.executable, "-c", read], env=env, capture_output=True, text=True, timeout=120)
    assert p2.stdout.startswith("READ 1 2 "), p2.stdout + p2.stderr[-800:]
    assert db.exists()
