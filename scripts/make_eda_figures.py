"""Save EDA figures to reports/eda_*.png"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coach.config import REPORT_DIR
from coach.data_loader import load_all
from coach import eda

if __name__ == "__main__":
    d = load_all()
    print(eda.data_quality_table(d).to_string(index=False))
    for name, fig in [("resume_overview", eda.resume_overview(d["resumes"])), ("top_skills", eda.top_skills(d["resumes"], d["jds"])),
                      ("skill_cooccurrence", eda.skill_cooccurrence(d["resumes"])), ("role_skill_heatmap", eda.role_skill_heatmap(d["jds"])),
                      ("question_overview", eda.question_overview(d["questions"], d["train_questions"]))]:
        fig.savefig(REPORT_DIR / f"eda_{name}.png", dpi=130); print("saved", name)
