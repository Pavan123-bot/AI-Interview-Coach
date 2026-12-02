"""Generate data, fit embeddings, train + tune classifiers, write reports.   Run: python scripts/train_all.py"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coach.config import DATA_DIR, MODEL_DIR, REPORT_DIR
from coach.data_loader import load_all
from coach.embeddings import get_embedder
from coach import classifiers

if __name__ == "__main__":
    for d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
        d.mkdir(exist_ok=True, parents=True)
    data = load_all()
    for k in ("questions", "train_questions", "jds", "resumes"):
        data[k].to_csv(DATA_DIR / f"{k}.csv", index=False)
    print("datasets:", {k: len(v) for k, v in data.items() if v is not None})
    get_embedder(refit=True)
    q = classifiers.train_question_classifier(data)
    r = classifiers.train_resume_classifier(data)
    print("best question model:", q["best_model"], " | best resume model:", r["best_model"])
