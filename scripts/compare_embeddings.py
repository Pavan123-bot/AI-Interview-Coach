"""Embedding-model comparison -> reports/embedding_comparison.csv (+ png)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from coach.config import REPORT_DIR
from coach.data_loader import load_all
from coach import evaluation as E

if __name__ == "__main__":
    df = E.compare_embeddings(load_all())
    df.to_csv(REPORT_DIR / "embedding_comparison.csv", index=False)
    ok = df.dropna(subset=["jobfit_p10"])
    ax = ok.set_index("embedding")[["jobfit_p10", "jobfit_mrr", "retrieval_hit3", "retrieval_mrr"]].plot.bar(figsize=(9, 4), rot=20)
    ax.set_ylim(0, 1.05); ax.set_title("Embedding comparison (job-fit ranking and evidence retrieval)"); plt.tight_layout()
    plt.savefig(REPORT_DIR / "embedding_comparison.png", dpi=140)
    print(df.to_string(index=False))
