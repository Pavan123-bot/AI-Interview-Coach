import pytest
from coach.mastery import SkillMasteryTracker, TRACKED_SKILLS, skills_for_question, level_of
from coach import tracker as db


def q(skill, qtype="technical", qid="Q1"):
    return dict(qid=qid, type=qtype, skill=skill, question="x")


def test_ten_tracked_skills():
    assert set(TRACKED_SKILLS) == {"Python", "SQL", "Statistics", "Data Science", "Machine Learning", "Deep Learning", "NLP", "RAG", "Communication", "Behavioral/HR"}


def test_question_to_skill_mapping():
    assert skills_for_question(q("python")) == ["Python"]
    assert skills_for_question(q("scikit-learn")) == ["Machine Learning"]
    assert skills_for_question(q("a/b testing")) == ["Statistics"]
    assert skills_for_question(q("teamwork", "behavioral")) == ["Behavioral/HR"]
    assert skills_for_question(q("communication", "hr")) == ["Behavioral/HR"]
    assert skills_for_question(q("docker")) == []


def test_unassessed_until_asked():
    t = SkillMasteryTracker().table().set_index("skill")
    assert (t["level"] == "Not assessed").all() and (t["questions"] == 0).all()


def test_good_answers_raise_mastery_with_previous_current_change():
    t = SkillMasteryTracker()
    t.record(q("python"), 40, 1)
    ch = t.record(q("python", qid="Q2"), 90, 2)[0]
    row = t.table().set_index("skill").loc["Python"]
    assert row["questions"] == 2 and row["avg_score"] == 65.0
    assert row["current_pct"] > row["previous_pct"] and row["change_pts"] > 0
    assert round(ch["after"] * 100, 1) == row["current_pct"] and round(ch["before"] * 100, 1) == row["previous_pct"]
    assert "rose" in ch["reason"] and "Hard" in ch["reason"]


def test_bad_answer_lowers_and_explains_missed_points():
    t = SkillMasteryTracker()
    ch = t.record(q("sql"), 20, 0, missed=["window functions", "partition by"], flagged=1)[0]
    assert ch["after"] < ch["before"] and "fell" in ch["reason"] and "window functions" in ch["reason"] and "unsupported" in ch["reason"]
    assert "window functions" in t.recommend("SQL")


def test_harder_question_moves_more():
    a, b = SkillMasteryTracker(), SkillMasteryTracker()
    up_easy = a.record(q("nlp"), 90, 0)[0]["change"]
    up_hard = b.record(q("nlp"), 90, 3)[0]["change"]
    assert up_hard > up_easy


def test_levels_and_trend():
    assert [level_of(m) for m in (0.1, 0.4, 0.55, 0.7, 0.9)] == ["Beginner", "Developing", "Intermediate", "Advanced", "Expert"]
    t = SkillMasteryTracker()
    for s in (30, 35, 40, 80, 85, 90):
        t.record(q("rag"), s, 1)
    assert t.trend("RAG") == "Improving"
    t2 = SkillMasteryTracker(); t2.record(q("rag"), 50, 1)
    assert t2.trend("RAG") == "Not enough data"


def test_communication_updated_by_clarity_only_partially():
    t = SkillMasteryTracker()
    t.record(q("docker"), 70, 1, components={"clarity": 90})
    assert t.skills["Communication"].n == 1
    assert t.skills["Python"].n == 0


def test_session_integration_and_sqlite_persistence(tmp_path, ds_ctx, bank):
    from coach.pipeline import load_question_bank
    path = tmp_path / "h.sqlite"
    sess = ds_ctx.new_session(load_question_bank(), mode="Technical", role="Data Scientist")
    sid = db.new_session("T", "Job", 70.0, path)
    for score in (55, 80, 85):
        qn = sess.next_question()
        rec = sess.record(qn, score, components={"clarity": 70})
        db.log_answer(sid, dict(rec, flagged=0), path)
    assert any(r.n for r in sess.skills.skills.values())
    ev = db.mastery_events(path)
    assert len(ev) >= 3
    rebuilt = db.load_mastery_tracker(path)
    for sk, st in sess.skills.skills.items():
        assert rebuilt.skills[sk].current == pytest.approx(st.current, abs=1e-3)
        assert rebuilt.skills[sk].n == st.n
    assert len(db.sessions(path)) == 1 and len(db.answers(path)) == 3
