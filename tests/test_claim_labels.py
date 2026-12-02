import pytest
from coach.claim_detector import ClaimDetector, split_claims, LABELS
from coach.resume_parser import parse_resume

RESUME = """Ananya Rao
Skills: Python, SQL, scikit-learn, pandas
Experience
Data Science Intern - Acme Analytics (2023-2024)
- Built a churn prediction model with scikit-learn that improved recall by 12%
- Automated weekly SQL reports for the sales team
Projects
Resume Screener
- Developed an NLP resume classifier in Python reaching 91% accuracy
Education
B.Tech Computer Science, 2024
"""


@pytest.fixture(scope="module")
def det():
    return ClaimDetector(parse_resume(RESUME))


def test_supported(det):
    r = det.check_sentence("I built a churn prediction model with scikit-learn.")
    assert r.verdict == "supported" and r.label == "Supported"


def test_supported_paraphrase_not_exact_words(det):
    r = det.check_sentence("I created a model in scikit-learn to predict customer churn.")
    assert r.verdict == "supported"


def test_unsupported(det):
    r = det.check_sentence("I led a team of 20 engineers at Google building Kubernetes clusters.")
    assert r.verdict == "unsupported" and r.label == "Unsupported" and r.issues


def test_partially_supported_compound(det):
    r = det.check_sentence("I automated weekly SQL reports for the sales team and I led a team of 15 engineers at Google.")
    assert r.verdict == "partial" and r.label == "Partially Supported"
    assert len(r.parts) == 2
    assert {p.verdict for p in r.parts} == {"supported", "unsupported"}


def test_partial_not_flagged_but_counted(det):
    res = det.check_answer("I automated weekly SQL reports for the sales team and I led a team of 15 engineers at Google.")
    assert res["n_partial"] == 1 and res["n_flagged"] == 0 and 0 < res["evidence_coverage"] < 1


def test_general_and_disclaimer_not_unsupported(det):
    assert det.check_sentence("A confusion matrix shows true and false positives.").verdict == "general"
    assert det.check_sentence("I have not used Kubernetes directly and I am keen to learn it.").verdict == "general"


def test_split_claims():
    assert len(split_claims("I built a model and deployed it to AWS.")) == 2
    assert split_claims("I used Python and SQL for analysis.") == ["I used Python and SQL for analysis."]


def test_labels_cover_all():
    assert {"Supported", "Partially Supported", "Unsupported"} <= set(LABELS.values())


def test_evaluator_reports_partial(ds_ctx):
    q = {"qid": "x", "type": "technical", "skill": "python", "difficulty": "Easy", "question": "How have you used Python?", "key_points": "libraries;projects"}
    res = ds_ctx.evaluate(q, "I used Python for projects and I led a team of 40 engineers at Google.")
    assert res["claims"]["n_flagged"] + res["claims"]["n_partial"] >= 1
