"""Secrets and privacy checks."""
import logging, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

PATTERNS = [re.compile(p) for p in (r"sk-ant-[A-Za-z0-9_\-]{10,}", r"sk-[A-Za-z0-9]{32,}", r"AKIA[0-9A-Z]{16}", r"ghp_[A-Za-z0-9]{30,}",
                                    r"(?i)(api[_-]?key|secret|password|token)\s*[=:]\s*['\"][A-Za-z0-9_\-]{16,}['\"]")]


def test_no_secrets_in_repository_files():
    bad = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".toml", ".txt", ".example", ".csv", ".json", ".yml", ".yaml", ".cfg"} and ".pytest_cache" not in str(p) and p.stat().st_size < 3_000_000:
            txt = p.read_text(errors="ignore")
            bad += [f"{p.relative_to(ROOT)}: {pat.pattern}" for pat in PATTERNS if pat.search(txt)]
    assert not bad, bad


def test_env_ignored_and_example_has_placeholders_only():
    ig = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in ig and "*.sqlite" in ig
    for line in (ROOT / ".env.example").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#") and "KEY" in line.split("=")[0].upper():
            assert not line.split("=", 1)[1].split("#")[0].strip(), line


def test_candidate_answers_are_not_written_to_logs(caplog, tmp_path):
    from coach import tracker
    from coach.pipeline import build_context, load_question_bank
    ctx = build_context((ROOT / "sample" / "sample_resume_data_scientist.txt").read_text(), (ROOT / "sample" / "sample_job_data_scientist.txt").read_text())
    secret = "ZEBRAQUOKKA-private-sentence about my personal life"
    with caplog.at_level(logging.DEBUG):
        sess = ctx.new_session(load_question_bank(), seed=0, mode="Technical")
        q = sess.next_question()
        det = ctx.evaluate_full(q, secret + ". A tuple is immutable.")
        sid = tracker.new_session("T", "J", 1.0, path=tmp_path / "h.sqlite")
        tracker.log_answer(sid, sess.record(q, det["score"], components=det["components"]), path=tmp_path / "h.sqlite", detail=det)
    assert "ZEBRAQUOKKA" not in caplog.text
