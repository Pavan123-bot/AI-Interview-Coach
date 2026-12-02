"""Initial retrieval vs reranked retrieval (real calculated metrics).  Usage: python scripts/evaluate_reranking.py"""
import sys, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coach.config import DATA_DIR, REPORT_DIR
from coach.evaluation import evaluate_reranking

if __name__ == "__main__":
    res = evaluate_reranking(pd.read_csv(DATA_DIR / "resumes.csv"), pd.read_csv(DATA_DIR / "questions.csv"), n_resumes=80, seed=303)
    (REPORT_DIR / "reranking_evaluation.json").write_text(json.dumps(res, indent=2))
    rows = []
    for kind, d in res.items():
        for stage, m in d.items():
            rows.append(dict(query_set=kind, stage=stage, **m))
    df = pd.DataFrame(rows); df.to_csv(REPORT_DIR / "reranking_evaluation.csv", index=False)
    print(df.to_string(index=False))
