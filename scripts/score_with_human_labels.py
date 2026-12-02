"""Evaluate the system against YOUR hand labels.  Usage: python scripts/score_with_human_labels.py [labels_filled.xlsx]"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coach.config import REPORT_DIR
from coach.labeling import LABEL_DIR, score_labels

if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else LABEL_DIR / "labels_filled.xlsx"
    res = score_labels(path)
    (REPORT_DIR / "human_label_evaluation.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
