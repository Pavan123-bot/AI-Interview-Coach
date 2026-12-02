import sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def ds_ctx():
    from coach.pipeline import build_context
    S = ROOT / "sample"
    return build_context((S / "sample_resume_data_scientist.txt").read_text(), (S / "sample_job_data_scientist.txt").read_text())


@pytest.fixture(scope="session")
def bank():
    from coach.pipeline import load_question_bank
    return load_question_bank()
