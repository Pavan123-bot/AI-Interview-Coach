"""Run all component validations and write reports/evaluation.json + reports/evaluation.md"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from coach.config import REPORT_DIR
from coach.data_loader import load_all
from coach import evaluation as E

if __name__ == "__main__":
    d = load_all(); out = {}
    t = time.time(); out["job_fit_ranking"] = E.evaluate_jobfit(d["resumes"], d["jds"]); print("jobfit", out["job_fit_ranking"], round(time.time() - t))
    t = time.time(); out["claim_detection"], _ = E.evaluate_claims(d["resumes"], n_resumes=120, seed=99); print("claims", out["claim_detection"], round(time.time() - t))
    t = time.time(); out["answer_scoring"], _ = E.evaluate_answer_scorer(d["resumes"], d["jds"], d["questions"]); print("answers", out["answer_scoring"], round(time.time() - t))
    out["adaptive_engine"] = E.evaluate_adaptive(d["questions"]); print("adaptive", out["adaptive_engine"])
    t = time.time(); out["grounding"] = E.evaluate_grounding(d["resumes"], d["jds"], d["questions"]); print("grounding", out["grounding"], round(time.time() - t))
    (REPORT_DIR / "evaluation.json").write_text(json.dumps(out, indent=2))

    import write_evaluation_report
    write_evaluation_report.main()           # reports/evaluation.md is generated from the saved result files
