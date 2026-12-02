import pandas as pd
import pytest
from coach.taxonomy import extract_skills, are_related
from coach.resume_parser import parse_resume
from coach.job_parser import parse_job
from coach.jobfit import score_fit


def test_skill_extraction_handles_aliases_and_symbols():
    s = extract_skills("Worked with sklearn, CI/CD pipelines, C++ and Node.js; deployed on Amazon Web Services.")
    for k in ("scikit-learn", "ci/cd", "c++", "node.js", "aws"):
        assert k in s


def test_ambiguous_short_skills_are_not_false_positives():
    assert "go" not in extract_skills("We will go live next week and I like to go running")
    assert "r" not in extract_skills("Our R&D team is great")
    assert "r" in extract_skills("Languages: Python, R, SQL")


def test_related_skills():
    assert are_related("pytorch", "tensorflow") and are_related("docker", "kubernetes")


def test_resume_parsing(ds_ctx):
    p = ds_ctx.profile
    assert p.name == "Ananya Rao" and p.years_experience == 2.0
    assert {"python", "sql", "scikit-learn"} <= set(p.skills)
    assert len(p.projects) == 2 and p.projects[0]["name"] == "Hospital readmission prediction"
    assert any("churn" in e.text for e in p.evidence)
    assert "84%" in p.numbers


def test_job_parsing(ds_ctx):
    j = ds_ctx.job
    assert j.title == "Data Scientist" and j.years_required == 2.0
    assert j.required["python"] == 1.0 and j.preferred["nlp"] == 0.5 and "nlp" not in j.required


def test_jobfit_matched_partial_missing(ds_ctx):
    f = ds_ctx.fit
    status = {r["skill"]: r["status"] for r in f["rows"]}
    assert status["python"] == "matched" and status["kubernetes"] == "partial"      # docker is related
    assert status["spark"] == "missing"
    assert 0 <= f["overall"] <= 100 and abs(sum(f["weights"].values()) - 1) < 1e-9


def test_jobfit_prefers_matching_role():
    from coach.synth import build_resumes, build_job_descriptions
    rs, js = build_resumes(16), build_job_descriptions(2)
    ds_resume = parse_resume(rs[rs.category == "Data Scientist"].text.iloc[0])
    own = score_fit(ds_resume, parse_job(js[js.role == "Data Scientist"].text.iloc[0]))["overall"]
    other = score_fit(ds_resume, parse_job(js[js.role == "Frontend Developer"].text.iloc[0]))["overall"]
    assert own > other + 15


def test_unstructured_resume_does_not_crash():
    p = parse_resume("I like coding in Python and have built a few apps with Flask.")
    assert "python" in p.skills and p.evidence
