import json, pytest
from coach import tracker as db, analytics
from coach.pipeline import load_question_bank


def _play(ctx, path, n=3, mode="Technical", lock=None):
    bank = load_question_bank()
    sess = ctx.new_session(bank, mode=mode, role="Data Scientist", difficulty=lock, lock_difficulty=lock is not None)
    sid = db.new_session(ctx.profile.name, ctx.job.title, ctx.fit["overall"], path, config=dict(role="Data Scientist", mode=mode))
    ids = []
    for _ in range(n):
        q = sess.next_question()
        det = ctx.evaluate_full(q, ctx.suggest_answer(q).text)
        rec = sess.record(q, det["score"], flagged=det["claims"]["n_unsupported"], components=det["components"], missed=[k["point"] for k in det["keypoints"] if not k["hit"]])
        ids.append(db.log_answer(sid, rec, path, detail=det))
    return sess, sid, ids


def test_evaluate_full_is_serialisable_and_complete(ds_ctx):
    q = load_question_bank().query("type == 'technical'").iloc[0].to_dict()
    d = ds_ctx.evaluate_full(q, ds_ctx.suggest_answer(q).text)
    json.dumps(d)
    assert set(d["dimensions"]) == {"technical", "relevance", "completeness", "communication", "resume_alignment", "evidence_grounding"}
    assert d["evidence"] and {"text", "section", "page", "retrieval_score", "rerank_score"} <= set(d["evidence"][0])
    assert d["improved_answer"] and d["claims"]["items"]
    assert all({"label", "explanation", "verdict"} <= set(c) for c in d["claims"]["items"])


def test_storage_roundtrip_and_config(ds_ctx, tmp_path):
    path = tmp_path / "h.sqlite"
    sess, sid, ids = _play(ds_ctx, path)
    d = db.answer_detail(ids[0], path)
    assert d["question"] and d["answer"] and d["evidence"]
    assert db.session_config(sid, path)["mode"] == "Technical"
    assert len(analytics.answer_choices(path)) == 3


def test_analytics_from_real_rows(ds_ctx, tmp_path):
    path = tmp_path / "h.sqlite"
    assert analytics.overview(path) is None and analytics.recent_activity(path=path).empty
    _play(ds_ctx, path, n=4, mode="Mixed")
    o = analytics.overview(path)
    assert o["n_answers"] == 4 and o["n_sessions"] == 1 and 0 <= o["avg_score"] <= 100 and o["avg_grounding"] is not None
    assert len(analytics.recent_activity(3, path)) == 3
    assert analytics.category_performance(path)["questions"].sum() == 4
    assert list(analytics.claims_by_session(path).columns) == ["session_id", "supported", "partial", "unsupported"]
    assert len(analytics.difficulty_progression(path)) == 4


def test_old_database_is_migrated(tmp_path):
    import sqlite3
    p = tmp_path / "old.sqlite"
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE sessions(id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL, candidate TEXT, job TEXT, fit REAL, readiness REAL)")
    c.execute("CREATE TABLE answers(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, ts REAL, qid TEXT, qtype TEXT, topic TEXT, difficulty TEXT, score REAL, flagged INTEGER, components TEXT, mastery_after REAL)")
    c.commit(); c.close()
    assert db.sessions(p).empty and db.answer_detail(1, p) is None


def test_why_this_question_is_derived_from_state(ds_ctx):
    sess = ds_ctx.new_session(load_question_bank(), mode="Technical", role="Data Scientist")
    q = sess.next_question()
    assert "First question" in sess.last_reason
    sess.record(q, 92, components={"clarity": 80})
    sess.next_question()
    assert "9.2/10" in sess.last_reason and ("increased" in sess.last_reason or "kept" in sess.last_reason)
    sess2 = ds_ctx.new_session(load_question_bank(), mode="Technical")
    q2 = sess2.next_question(); sess2.record(q2, 20, components={"clarity": 50})
    sess2.next_question()
    assert "decreased" in sess2.last_reason or "Follow-up" in sess2.last_reason


def test_fixed_difficulty_is_locked(ds_ctx):
    sess = ds_ctx.new_session(load_question_bank(), mode="Technical", difficulty="Hard", lock_difficulty=True)
    for sc in (95, 98, 96):
        q = sess.next_question(); sess.record(q, sc, components={"clarity": 90})
    assert sess.level_name == "Hard" and "fixed" in sess.last_reason
