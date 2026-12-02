import pandas as pd, pytest
from coach import config
from coach.question_selector import plan_interview, score_candidates, pick_best, mode_pool
from coach.validation import ValidationError
from coach.classifiers import predict_question_type
from coach.pipeline import load_question_bank

SCENARIO_QS = ["Imagine your training data has many missing values. What would you do?",
               "Suppose your API becomes slow after a traffic spike. How would you handle it?"]


@pytest.fixture(scope="module")
def qbank():
    return load_question_bank()


def test_bank_has_all_types(qbank):
    assert set(qbank["type"]) == set(config.QUESTION_TYPES)
    assert (qbank["type"] == "scenario").sum() >= 20


@pytest.mark.parametrize("mode", config.INTERVIEW_MODES)
def test_every_mode_plans_and_runs(mode, ds_ctx, qbank):
    plan = plan_interview(qbank, mode=mode, role="Data Scientist", n=6, candidate_skills=ds_ctx.profile.skills, job_weights=ds_ctx.job.all_weights)
    assert len(plan) == 6 and len({q["qid"] for q in plan}) == 6
    allowed = set(config.MODE_TYPES[mode])
    assert {q["type"] for q in plan} <= allowed
    if mode == "Mixed":
        assert len({q["type"] for q in plan}) >= 4
    # run through the adaptive session too
    sess = ds_ctx.new_session(qbank, mode=mode, role="Data Scientist")
    for _ in range(4):
        q = sess.next_question()
        assert q["type"] in allowed
        ans = ds_ctx.suggest_answer(q).text
        res = ds_ctx.evaluate(q, ans)
        assert 0 <= res["score"] <= 100
        sess.record(q, res["score"])
    assert sess.level_name in config.DIFFICULTY_LEVELS


def test_selection_is_deterministic(qbank, ds_ctx):
    kw = dict(mode="Mixed", role="ML Engineer", n=8, candidate_skills=ds_ctx.profile.skills, job_weights=ds_ctx.job.all_weights)
    assert [q["qid"] for q in plan_interview(qbank, **kw)] == [q["qid"] for q in plan_interview(qbank, **kw)]


def test_role_changes_selection(qbank):
    sk = {"python": 1}
    a = {q["skill"] for q in plan_interview(qbank, mode="Technical", role="Data Analyst", n=6, candidate_skills=sk)}
    b = {q["skill"] for q in plan_interview(qbank, mode="Technical", role="Software Engineer", n=6, candidate_skills=sk)}
    assert a != b
    assert {"sql", "data visualization", "excel", "tableau", "power bi", "statistics"} & a


def test_difficulty_and_weak_topic_priority(qbank):
    pool = mode_pool(qbank, "Technical")
    hard = pick_best(score_candidates(pool, role="Data Scientist", target_level=3))
    easy = pick_best(score_candidates(pool, role="Data Scientist", target_level=0))
    assert config.DIFFICULTY_LEVELS.index(hard["difficulty"]) > config.DIFFICULTY_LEVELS.index(easy["difficulty"])
    base = score_candidates(pool, role=None, target_level=1)
    weak = score_candidates(pool, role=None, target_level=1, mastery={"python": 0.1})
    assert weak.loc[weak["skill"] == "python", "priority"].mean() > base.loc[base["skill"] == "python", "priority"].mean()


def test_invalid_inputs(qbank):
    for kw in (dict(mode="Casual", role="Data Scientist", n=3), dict(mode="Mixed", role="Chef", n=3), dict(mode="Mixed", role="Data Scientist", n=0),
               dict(mode="Mixed", role="Data Scientist", n=3, difficulty="Insane")):
        with pytest.raises(ValidationError):
            plan_interview(qbank, **kw)


def test_scenario_questions_classified():
    for q in SCENARIO_QS:
        assert predict_question_type(q)[0] == "scenario"
    assert predict_question_type("Tell me about a time you resolved a conflict with a teammate.")[0] == "behavioral"
    assert predict_question_type("What is the difference between a list and a tuple?")[0] == "technical"
    assert predict_question_type("Walk me through the architecture of your capstone project.")[0] == "project"


def test_scenario_answer_is_grounded(ds_ctx, qbank):
    q = qbank[qbank["type"] == "scenario"].iloc[0].to_dict()
    a = ds_ctx.suggest_answer(q)
    assert a.text and a.mode == "offline-scenario"
    assert ds_ctx.evaluate(q, a.text)["claims"]["n_flagged"] == 0
