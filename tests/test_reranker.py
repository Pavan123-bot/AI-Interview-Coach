import io
import pytest
from coach.pipeline import build_context
from coach.reranker import EvidenceReranker
from coach.resume_parser import parse_resume

RESUME = """Ravi Kumar
Skills: Python, SQL, scikit-learn, Docker
Experience
Data Analyst - Beta Corp (2022-2024)
- Built SQL dashboards that cut weekly reporting time by 40%
- Mentored 2 junior analysts on query optimisation
Projects
Churn Predictor
- Trained a scikit-learn model that reached 88% recall on churn data
- Deployed the model in a Docker container behind a Flask API
Education
B.Tech Computer Science, 2022
"""
JD = "Data Scientist. Requirements: Python, SQL, machine learning, scikit-learn. Preferred: Docker. Build models and communicate insights to stakeholders."


@pytest.fixture(scope="module")
def ctx():
    return build_context(RESUME, JD)


def test_results_keep_required_fields(ctx):
    out = ctx.retriever.retrieve_reranked("How have you used scikit-learn?", k=3, skill="scikit-learn")
    assert out
    for r in out:
        for key in ("text", "section", "page", "retrieval_score", "rerank_score", "final_rank", "initial_rank", "evidence"):
            assert key in r
        assert r["page"] == 1 and isinstance(r["rerank_score"], float)
    assert [r["final_rank"] for r in out] == list(range(1, len(out) + 1))


def test_rerank_changes_or_confirms_order_with_scores(ctx):
    cands = ctx.retriever.retrieve("Tell me about your model deployment", k=10)
    out = EvidenceReranker(ctx.retriever).rerank("Tell me about your model deployment", cands, k=len(cands), qtype="project")
    assert len(out) == len(cands)
    assert set(id(o["evidence"]) for o in out) == set(id(c["evidence"]) for c in cands)     # reranks, does not invent
    assert out[0]["rerank_score"] >= min(o["rerank_score"] for o in out)


def test_reranker_promotes_concrete_evidence_over_heading(ctx):
    out = ctx.retriever.retrieve_reranked("What did you do in the Churn Predictor project?", k=3, qtype="project")
    assert out[0]["text"] != "Churn Predictor"
    assert out[0]["section"] == "projects"


def test_skill_question_prefers_skill_line(ctx):
    out = ctx.retriever.retrieve_reranked("Explain how you used Docker.", k=2, qtype="technical", skill="docker")
    assert "Docker" in out[0]["text"]


def test_boilerplate_does_not_drive_ranking(ctx):
    out = ctx.retriever.retrieve_reranked("Describe a time you mentored someone.", k=2, qtype="behavioral")
    assert "Mentored" in out[0]["text"]          # not the line that merely contains the word 'time'


def test_diversity_no_duplicate_lines(ctx):
    out = ctx.retriever.retrieve_reranked("What are your main achievements?", k=4, qtype="behavioral")
    texts = [o["text"] for o in out]
    assert len(texts) == len(set(texts))


def test_empty_candidates(ctx):
    assert EvidenceReranker(ctx.retriever).rerank("q", [], k=3) == []


def test_page_numbers_from_pdf():
    from reportlab.pdfgen import canvas
    from coach.text_utils import read_pages, read_any
    buf = io.BytesIO(); c = canvas.Canvas(buf)
    lines1 = ["Ravi Kumar", "Skills: Python, SQL", "Experience", "Data Analyst - Beta Corp (2022-2024)", "- Built SQL dashboards that cut reporting time by 40%"]
    lines2 = ["Projects", "Churn Predictor", "- Trained a scikit-learn model that reached 88% recall on churn data", "Education", "B.Tech Computer Science, 2022"]
    for page in (lines1, lines2):
        y = 800
        for ln in page:
            c.drawString(60, y, ln); y -= 20
        c.showPage()
    c.save(); buf.seek(0); buf.name = "r.pdf"
    pages = read_pages(buf, "r.pdf"); buf.seek(0)
    text = read_any(buf, "r.pdf")
    prof = parse_resume(text, pages=pages)
    by_text = {e.text: e.page for e in prof.evidence}
    assert len(pages) == 2
    assert any(pg == 1 and "SQL dashboards" in t for t, pg in by_text.items())
    assert any(pg == 2 and "scikit-learn model" in t for t, pg in by_text.items())
