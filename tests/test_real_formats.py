"""Real-file formats: PDF and DOCX resumes with real bullets, caps headings, 'Role, Company | dates' lines."""
import pytest
from pathlib import Path
from coach.text_utils import read_any
from coach.resume_parser import parse_resume
from coach.pipeline import build_context
from coach.answer_generator import split_action_result, expand_query, _split_heading

TEXT = (Path(__file__).resolve().parent.parent / "sample" / "sample_resume_ml_engineer_realformat.txt").read_text()
JD = (Path(__file__).resolve().parent.parent / "sample" / "sample_job_data_scientist.txt").read_text()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    reportlab = pytest.importorskip("reportlab")
    docx = pytest.importorskip("docx")
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    d = tmp_path_factory.mktemp("res")
    c = canvas.Canvas(str(d / "r.pdf"), pagesize=A4); y = 800
    for ln in TEXT.split("\n"):
        c.setFont("Helvetica", 10); c.drawString(40, y, ln.replace("•", "-").replace("–", "-")); y -= 14
    c.save()
    doc = docx.Document()
    for ln in TEXT.split("\n"):
        if ln.startswith("•"):
            doc.add_paragraph(ln[1:].strip(), style="List Bullet")
        elif ln.isupper() and ln.strip():
            doc.add_heading(ln.title(), level=2)
        else:
            doc.add_paragraph(ln)
    doc.save(d / "r.docx")
    (d / "r.txt").write_text(TEXT)
    return d


@pytest.mark.parametrize("name", ["r.txt", "r.pdf", "r.docx"])
def test_all_formats_parse_the_same_structure(files, name):
    p = parse_resume(read_any(files / name))
    assert p.years_experience == 3.5
    assert [x["name"] for x in p.projects] == ["Resume Screening Assistant", "Fake News Detector"]
    assert [len(e["bullets"]) for e in p.experience] == [3, 2]
    assert {"pytorch", "docker", "fastapi", "airflow", "nlp"} <= set(p.skills)
    assert "AWS Certified Cloud Practitioner" in p.certifications


def test_file_like_upload(files):
    with open(files / "r.pdf", "rb") as fh:                      # what Streamlit's uploader gives us
        assert "PRIYA NAIR" in read_any(fh, "resume.pdf")


def test_leadership_question_retrieves_mentoring_bullet():
    ctx = build_context(TEXT, JD)
    q = dict(question="Describe a time you led a team or took initiative without being asked.", type="behavioral", skill="teamwork", key_points="")
    ga = ctx.suggest_answer(q)
    assert any("Mentored" in u for u in ga.used_evidence) and "Action: I mentored" in ga.text


def test_result_clause_grammar():
    assert split_action_result("Automated pipelines with Airflow, cutting processing time by 40%.")[1].startswith("cutting")
    ctx = build_context(TEXT, JD)
    q = dict(question="Describe a time you improved a process or saved time or cost.", type="behavioral", skill="teamwork", key_points="")
    assert "I cut processing time by 40%" in ctx.suggest_answer(q).text


def test_heading_split_variants():
    assert _split_heading("Machine Learning Engineer, Flipkart | Jan 2023 - Present") == ("Machine Learning Engineer", "Flipkart")
    assert _split_heading("Analyst - CloudBridge (2023-2025)") == ("Analyst", "CloudBridge")
    assert _split_heading("Data Engineer at Zoho") == ("Data Engineer", "Zoho")


def test_real_resume_fabrication_caught():
    ctx = build_context(TEXT, JD)
    r = ctx.detector.check_answer("I led a team of 15 engineers at Google. I fine-tuned a BERT model on 40k labelled articles and reached 94% accuracy.")
    assert [c.verdict for c in r["results"]] == ["unsupported", "supported"]
