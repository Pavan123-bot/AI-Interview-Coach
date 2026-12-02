import numpy as np
import pytest
from coach.adaptive import update_mastery, next_level, AdaptiveSession
from coach import tracker
from coach.recommender import recommend, readiness


def test_answer_ordering(ds_ctx, bank):
    q = bank[bank["skill"] == "machine learning"].iloc[1].to_dict()
    from coach.answer_generator import generate_answer
    good = generate_answer(q, ds_ctx.profile, ds_ctx.job, ds_ctx.retriever, ds_ctx.fit).text
    weak = "Machine learning is a thing that many companies use these days and it is quite useful."
    off = "I enjoy cricket and watching movies on weekends with my friends and family."
    s = lambda a: ds_ctx.evaluate(q, a)["score"]
    assert s(good) > s(weak) > s(off) - 1 and s(good) > 55


def test_fabrication_is_penalised(ds_ctx, bank):
    q = bank[bank["skill"] == "docker"].iloc[0].to_dict()
    honest = "A Docker image is a read-only template with layers and a container is a running instance of it."
    fake = honest + " I used Docker at Google for 9 years and cut costs by 87%."
    r1, r2 = ds_ctx.evaluate(q, honest), ds_ctx.evaluate(q, fake)
    assert r2["score"] < r1["score"] and r2["penalty"] > 0 and r2["claims"]["n_flagged"] >= 1


def test_empty_and_tiny_answers(ds_ctx, bank):
    q = bank.iloc[0].to_dict()
    assert ds_ctx.evaluate(q, "")["score"] <= 15 and ds_ctx.evaluate(q, "ok")["score"] <= 15


def test_mastery_update_properties():
    assert update_mastery(0.5, 1.0, 2) > 0.5 > update_mastery(0.5, 0.0, 2)
    assert update_mastery(0.5, 1.0, 3) > update_mastery(0.5, 1.0, 0)        # hard question gives more credit
    assert update_mastery(0.5, 0.0, 0) < update_mastery(0.5, 0.0, 3)        # failing an easy one hurts more
    assert 0 <= update_mastery(0.99, 1.0, 3) <= 1


def test_level_transitions():
    assert next_level(1, 80, 0) == (2, 0) and next_level(1, 30, 0) == (0, 0) and next_level(3, 90, 0) == (3, 0) and next_level(0, 10, 0) == (0, 0)
    assert next_level(1, 68, 0) == (1, 1) and next_level(1, 68, 1) == (2, 0)


def test_adaptive_session_raises_and_lowers_difficulty(bank, ds_ctx):
    s = ds_ctx.new_session(bank, seed=1)
    for _ in range(5):
        s.record(s.next_question(), 90)
    assert s.level >= 2
    w = ds_ctx.new_session(bank, seed=1)
    for _ in range(5):
        w.record(w.next_question(), 20)
    assert w.level == 0


def test_no_repeated_questions_and_weak_topic_revisited(bank, ds_ctx):
    s = ds_ctx.new_session(bank, seed=2)
    seen = []
    for i in range(12):
        q = s.next_question(); seen.append(q["qid"]); s.record(q, 30 if i == 2 else 70)
        if i == 2:
            topic = s.topic_of(q)
            nxt = s.next_question()
            assert s.topic_of(nxt) == topic or nxt["skill"] == q["skill"]         # remedial follow-up
            s.asked.append(nxt["qid"]); s.turn -= 0
    assert len(seen) == len(set(seen))


def test_prior_mastery_from_resume(ds_ctx, bank):
    s = ds_ctx.new_session(bank)
    assert s.mastery["python"] > s.mastery["spark"]


def test_tracker_roundtrip(tmp_path):
    db = tmp_path / "h.sqlite"
    sid = tracker.new_session("A", "DS", 70.0, path=db)
    rec = dict(qid="Q1", type="technical", topic="sql", difficulty="Easy", score=80.0, flagged=0, components={"a": 1}, mastery_after=0.6)
    tracker.log_answer(sid, rec, path=db); tracker.close_session(sid, 72.0, path=db)
    ss = tracker.sessions(path=db)
    assert ss.loc[0, "n_answers"] == 1 and ss.loc[0, "readiness"] == 72.0
    assert len(tracker.answers(path=db)) == 1 and len(tracker.topic_progress(path=db)) == 1


def test_recommendations_and_readiness(ds_ctx, bank, tmp_path):
    s = ds_ctx.new_session(bank, seed=3)
    for _ in range(4):
        s.record(s.next_question(), 40)
    recs = recommend(ds_ctx.fit, s.mastery_table(), bank)
    assert recs and recs[0]["priority"] >= recs[-1]["priority"] and "why" in recs[0]
    rd = readiness(s.history, ds_ctx.fit, s.mastery_table())
    assert 0 <= rd["score"] <= 100 and rd["label"]
    assert readiness([], None, None)["score"] is None
