"""Export the datasets and key reports to one Excel workbook for early exploration (as in the proposal)."""
import sys, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coach.config import DATA_DIR, REPORT_DIR

if __name__ == "__main__":
    out = REPORT_DIR / "exploration.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        for n in ("questions", "resumes", "jds"):
            p = DATA_DIR / f"{n}.csv"
            if p.exists():
                df = pd.read_csv(p); df.to_excel(w, n, index=False)
                if n == "resumes": df["category"].value_counts().rename("count").to_frame().to_excel(w, "resume_class_balance")
                if n == "questions": df.groupby(["type"]).size().rename("count").to_frame().to_excel(w, "question_type_counts")
        for c in REPORT_DIR.glob("*.csv"):
            pd.read_csv(c).to_excel(w, c.stem[:31], index=False)
    print("written:", out)
