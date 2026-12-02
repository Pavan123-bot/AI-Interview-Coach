"""Central configuration.  Values come from environment variables (optionally loaded from a .env file).

Secrets (API keys) are never stored in source code and are never logged.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader (KEY=VALUE lines).  Uses python-dotenv semantics: real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SAMPLE_DIR = ROOT / "sample"
HISTORY_DB = Path(os.environ.get("COACH_DB_PATH", DATA_DIR / "history.sqlite"))
TAXONOMY_DIR = Path(os.environ.get("COACH_TAXONOMY_DIR", DATA_DIR / "taxonomy"))

SEED = 42
QUESTION_TYPES = ["technical", "hr", "behavioral", "project", "scenario"]
DIFFICULTY_LEVELS = ["Easy", "Medium", "Hard", "Expert"]
INTERVIEW_MODES = ["Technical", "HR", "Behavioral", "Project", "Scenario", "Mixed"]
TARGET_ROLES = ["Data Scientist", "ML Engineer", "AI Engineer", "Data Analyst", "NLP Engineer", "Software Engineer"]
SUPPORTED_UPLOADS = (".pdf", ".docx", ".txt", ".md")
MIN_QUESTIONS, MAX_QUESTIONS = 1, 30
MAX_TEXT_CHARS, MAX_ANSWER_CHARS, MAX_UPLOAD_MB = 200_000, 20_000, 10   # input size limits (characters / megabytes)
MIN_TEXT_CHARS = 30                      # shorter than this is treated as empty / not a real document

# optional backends / secrets (read from the environment only)
LOG_LEVEL = os.environ.get("COACH_LOG_LEVEL", "INFO").upper()
LOG_FILE = os.environ.get("COACH_LOG_FILE", "")
EMBEDDER = os.environ.get("COACH_EMBEDDER", "lsa").lower()
USE_NLI = os.environ.get("COACH_NLI", "0") == "1"
NLI_MODEL = os.environ.get("COACH_NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
LLM_MODEL = os.environ.get("COACH_LLM_MODEL", "claude-sonnet-4-5")


def anthropic_api_key() -> str | None:
    return os.environ.get("ANTHROPIC_API_KEY") or None


def backend_status() -> dict:
    """Which optional backends are active (never returns the key itself)."""
    return {"embedder": EMBEDDER, "nli": USE_NLI, "llm": anthropic_api_key() is not None}

# the four families the question classifier must recognise (HR and behavioural share one family)
QUESTION_FAMILY = {"technical": "Technical", "hr": "HR / Behavioral", "behavioral": "HR / Behavioral", "project": "Project-Based", "scenario": "Scenario-Based"}
# interview mode -> question types drawn from the bank
MODE_TYPES = {"Technical": ["technical"], "HR": ["hr"], "Behavioral": ["behavioral"], "Project": ["project"], "Scenario": ["scenario"],
              "Mixed": ["technical", "scenario", "project", "behavioral", "hr"]}
