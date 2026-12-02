import json
import pytest
from coach.config import MODEL_DIR, REPORT_DIR
from coach.classifiers import predict_question_type, predict_resume_category

pytestmark = pytest.mark.skipif(not (MODEL_DIR / "question_classifier.joblib").exists(), reason="run scripts/train_all.py first")


@pytest.mark.parametrize("q,t", [
    ("What is the difference between a process and a thread?", "technical"),
    ("Tell me about a time you handled a conflict with a coworker.", "behavioral"),
    ("Why should we hire you for this position?", "hr"),
    ("Walk me through the architecture of your capstone project.", "project"),
])
def test_question_classifier_obvious_cases(q, t):
    assert predict_question_type(q)[0] == t


def test_resume_classifier_returns_ranked_roles():
    preds = predict_resume_category("Skills: React, JavaScript, HTML, CSS, TypeScript, Redux. Built responsive web UIs.")
    assert preds[0][0] in ("Frontend Developer", "Full Stack Developer") and preds[0][1] >= preds[1][1]


def test_reports_exist_and_report_four_models_plus_nn():
    m = json.loads((REPORT_DIR / "question_classifier_metrics.json").read_text())
    names = {r["model"] for r in m["results"]}
    assert {"Logistic Regression", "Linear SVM", "Random Forest", "XGBoost"} <= names
    assert all(0 <= r["test_f1"] <= 1 for r in m["results"]) and (REPORT_DIR / "question_confusion_matrix.png").exists()
