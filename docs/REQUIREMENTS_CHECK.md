# Final capstone requirement check

"Tested" = an automated test or a recorded run passed. "Implemented but not tested" and "Not implemented" are stated literally.

| Requirement | Implemented | Tested | Evidence / file |
|---|---|---|---|
| Resume / JD analysis | Yes | Yes | `coach/resume_parser.py`, `job_parser.py`; `tests/test_core.py`, `tests/test_real_formats.py`, UI full-flow test |
| Skill extraction | Yes | Yes | `coach/taxonomy.py`; parser tests |
| Job-fit scoring | Yes | Yes (synthetic only) | `coach/job_fit.py`; `reports/evaluation.md` (TF-IDF baseline scores slightly higher on P@10) |
| Question classification | Yes | Yes (synthetic, n=64 test) | `coach/classifiers.py`; `reports/question_model_comparison.csv` |
| Evidence retrieval | Yes | Yes (synthetic) | `coach/retriever.py`; `reports/reranking_evaluation.csv` |
| RAG answer generation | Yes (offline extractive) | Yes (offline); **LLM mode implemented but not tested** | `coach/answer_generator.py`; grounding 99.65% on synthetic |
| Answer evaluation | Yes | Yes vs synthetic levels only; **not vs humans** | `coach/answer_evaluator.py`; Spearman 0.869 |
| Unsupported claim detection | Yes (3 labels) | Yes (synthetic) | `coach/claim_detector.py`; `tests/test_claim_labels.py` |
| Adaptive difficulty | Yes | Yes (simulation + unit tests) | `coach/adaptive.py`; `tests/test_modes_selector.py` |
| Skill mastery | Yes (10 skills) | Yes | `coach/mastery.py`; `tests/test_mastery.py` |
| Streamlit dashboard / UI (12 pages) | Yes | Yes (headless AppTest; no real-browser check) | `app/`; `tests/test_ui_apptest.py` |
| Voice answers | Yes | Partly: offline engine + controller tested; **microphone widget and faster-whisper not tested** | `coach/speech.py` |
| EDA | Yes | Yes (scripts run) | `coach/eda.py`, `reports/eda_*.png` |
| Model comparison | Yes | Yes | `reports/question_model_comparison.csv`, `resume_model_comparison.csv` |
| Evaluation metrics | Yes | Yes | `reports/evaluation.md` |
| Human evaluation workflow | Workflow implemented; **human evaluation not done** (no labels) | Scoring code tested on fixtures | `coach/labeling.py`, `scripts/score_with_human_labels.py` |
| NLI validation | Implemented but untested (only fallback tested) | No | `coach/claim_detector.py` (`COACH_NLI`) |
| Dataset documentation | Yes: all datasets are synthetic/hand-authored; no real dataset | n/a | README section 4 |
| Response persistence | Yes | Yes (incl. restart in separate processes, migration) | `coach/tracker.py`; `tests/test_history.py` |
| Interview history | Yes | Yes | `app/pages/interview_history.py`; `tests/test_ui_apptest.py` |
| Old-vs-new comparison | Yes | Yes | `coach/history.py`; `tests/test_history.py` |
| Skill progress comparison | Yes | Yes | `history.skill_compare` |
| Analytics / trends | Yes | Yes | `progress_analytics.py`, history Trend tab |
| Repeated weakness detection | Yes | Yes | `history.weaknesses` |
| Privacy / security | Yes | Yes | `tests/test_security.py`, README section 10 |
| Deployment readiness | Partly: runs locally with `streamlit run`; **no Dockerfile / hosted deployment** | Local start + health check only | README section 1 |
