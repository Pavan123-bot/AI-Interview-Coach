import re
import pytest
from coach.claim_detector import ClaimDetector
from coach.answer_generator import generate_answer


def _q(bank, skill=None, qtype=None, i=0):
    df = bank
    if skill:
        df = df[df["skill"] == skill]
    if qtype:
        df = df[df["type"] == qtype]
    return df.iloc[i].to_dict()


def test_true_claim_is_supported(ds_ctx):
    r = ds_ctx.detector.check_sentence("I built a customer churn model with Python, scikit-learn and XGBoost and improved recall to 84%.")
    assert r.verdict == "supported"


@pytest.mark.parametrize("sentence,needle", [
    ("I used Kubernetes extensively to run production clusters.", "kubernetes"),
    ("I improved model accuracy to 99% at my last job.", "99%"),
    ("I worked at Netflix as a senior engineer.", "Netflix"),
    ("I have 8 years of experience in data science.", "years"),
    ("I hold a PhD in machine learning.", "PhD"),
])
def test_fabricated_claims_are_flagged(ds_ctx, sentence, needle):
    r = ds_ctx.detector.check_sentence(sentence)
    assert r.verdict == "unsupported"
    assert any(needle.lower() in i.lower() for i in r.issues)


def test_general_knowledge_and_honest_gaps_are_not_flagged(ds_ctx):
    assert ds_ctx.detector.check_sentence("A hash table has average O(1) lookup time.").verdict == "general"
    assert ds_ctx.detector.check_sentence("I have not used Kubernetes directly yet and I am keen to learn it.").verdict == "general"
    assert ds_ctx.detector.check_sentence("Situation: [describe the situation in one sentence].").verdict == "general"


def test_generated_answers_never_contain_unsupported_claims(ds_ctx, bank):
    """Core promise of the project: grounded answers pass their own claim check."""
    bad = []
    for _, row in bank.sample(135, random_state=3).iterrows():
        q = row.to_dict()
        ga = generate_answer(q, ds_ctx.profile, ds_ctx.job, ds_ctx.retriever, ds_ctx.fit)
        res = ds_ctx.detector.check_answer(ga.text)
        if res["n_flagged"]:
            bad.append((q["question"], [f.sentence for f in res["flagged"]]))
    assert not bad, bad[:3]


def test_missing_skill_gets_honest_bridge_not_invention(ds_ctx, bank):
    q = _q(bank, skill="kubernetes")
    ga = generate_answer(q, ds_ctx.profile, ds_ctx.job, ds_ctx.retriever, ds_ctx.fit)
    assert "kubernetes" in ga.gaps and "not used" in ga.text.lower()
    assert "docker" in ga.text.lower()           # related skill the candidate really has


def test_technical_answer_uses_resume_evidence(ds_ctx, bank):
    q = _q(bank, skill="sql", i=0)
    ga = generate_answer(q, ds_ctx.profile, ds_ctx.job, ds_ctx.retriever, ds_ctx.fit)
    assert ga.used_evidence and any("sql" in e.lower() for e in ga.used_evidence)


def test_star_answer_structure(ds_ctx, bank):
    q = _q(bank, qtype="behavioral")
    ga = generate_answer(q, ds_ctx.profile, ds_ctx.job, ds_ctx.retriever, ds_ctx.fit)
    for part in ("Situation:", "Task:", "Action:", "Result:"):
        assert part in ga.text


def test_retriever_returns_relevant_line(ds_ctx):
    hits = ds_ctx.retriever.retrieve("Tell me about your Tableau dashboards", k=3)
    assert hits and any("tableau" in h["evidence"].text.lower() for h in hits)
