# CP2 report support: how the system works

Use this together with `reports/evaluation.md` (all numbers) and `README.md`. Everything below describes code that exists in this repository. All reported metrics come from synthetic or hand-authored data and must not be read as real-world accuracy.

## 1. End-to-end architecture
```
Resume + Job description
  → Parsing (resume_parser, job_parser)           sections, skills, education, experience, projects
  → Skill extraction (taxonomy, aliases)           ~10 tracked skills + broader skill list
  → Job fit (jobfit)                               weighted explainable score; matched / partial / missing skills
  → Question classification (classifiers)          technical / HR / behavioral / project / scenario
  → Evidence retrieval (retriever)                 BM25 + LSA dense (FAISS) + skill boost
  → Reranking (reranker)                           semantic rerank with MMR
  → RAG answer generation (answer_generator)       grounded extractive answer (optional LLM)
  → Answer evaluation (answer_evaluator)           six dimensions + overall score
  → Claim detection (claim_detector)               supported / partially supported / unsupported
  → Adaptive difficulty (adaptive)                 next level + next question + explanation
  → Skill mastery (mastery)                        ten tracked skills, before/after each answer
  → Persistence (tracker, SQLite)                  sessions, responses, evidence, claims, mastery events
  → Analytics (history, analytics, report)         history, comparison, trends, weaknesses, PDF
```
The Streamlit UI (`app/`) contains no ML logic; pages call the `coach/` modules through `app/ui/state.py`.

## 2. Machine learning actually implemented and evaluated
- **Question-type classifier**: TF-IDF (word + char n-grams) → optional chi-square selection → one of five models (Logistic Regression, Linear SVM, Random Forest, XGBoost, MLP) tuned with cross-validated grid search; the model with the best CV F1 is saved. Evaluated on a held-out set of 64 hand-written questions (training adds template-augmented questions). The selected MLP does not have the best held-out F1; the test set is small.
- **Resume-category classifier**: the same five models on synthetic resumes (test n=96); scores are near-perfect because the synthetic classes are easy to separate.
- **Job-fit score** (not a trained model): weights required skills 0.36, preferred 0.09, projects 0.12, responsibilities 0.10, text similarity 0.15, experience 0.10, education 0.08. Compared with a TF-IDF cosine baseline and skill overlap on 32 JDs × 112 resumes; the TF-IDF baseline has higher P@10.
- **Embeddings**: LSA (TF-IDF + truncated SVD), compared with TF-IDF and several dimensions. SBERT is implemented but was not run.
- **Answer scoring and claim detection** are rule/similarity based, not trained; they were evaluated on generated data only.

## 3. RAG pipeline
1. **Evidence extraction**: the resume is split into evidence units (bullets/lines) keeping section and page.
2. **Retrieval**: score = w1·BM25 + w2·dense cosine (LSA, FAISS index) + w3·skill match boost (+ section bias for project/behavioural questions); weights differ by question type.
3. **Reranking**: the top candidates are reranked semantically (question and key-point coverage, MMR for diversity, blended with the first-stage score, heading-only lines demoted). Skill questions MRR 0.805 → 0.973 on synthetic queries; part of the project-question gain comes from demoting headings.
4. **Grounded generation**: the offline generator restates the retrieved resume lines and the question's key points and inserts `[placeholders]` where the resume has no detail; for technical questions it adds a hand-written reference answer. Optional LLM mode (needs `ANTHROPIC_API_KEY`) is implemented but untested against a real LLM.
5. **Claim verification**: each answer sentence is split into atomic claims; each personal claim is matched against retrieved evidence by lexical + semantic similarity, with checks for numbers, organisations, credentials and years. All supported → Supported; some supported → Partially Supported; none → Unsupported. Unsupported claims reduce the score (penalty = min(30, 10·unsupported + 3·partial)).

## 4. Answer evaluation
Components are combined with question-type weights (e.g. technical: completeness 0.35, relevance 0.20, evidence 0.15, resume alignment 0.10, JD alignment 0.10, clarity 0.10). Displayed dimensions: technical correctness = soft key-point coverage; relevance; completeness = strict key-point coverage (averaged with STAR coverage for behavioural/project questions); communication = clarity/length; resume alignment; evidence grounding = share of personal claims backed by the resume. The app checks coverage and resume support, not arbitrary facts.

## 5. Adaptive difficulty
Four levels (Easy, Medium, Hard, Expert). After each answer: score ≥ 75 → up one level; two consecutive scores ≥ 65 → up; score < 45 → down; otherwise unchanged (a fixed difficulty can be locked). The next question is the one at the nearest difficulty with the highest priority = 0.40·difficulty fit + 0.20·role weight + 0.15·job-skill weight + 0.10·candidate has the skill + 0.15·weakness of the topic (+0.05 for never-practised topics); in Mixed mode question types cycle (technical, scenario, project, technical, behavioural, scenario, HR). A score below 45 triggers a remedial follow-up on the same topic one level easier. Every decision is stored with a plain-language reason built from the real score and state. Validated by unit tests and simulated candidates only (no user study).

## 6. Skill mastery
Mastery (0-1) per tracked skill (Python, SQL, Statistics, Data Science, Machine Learning, Deep Learning, NLP, RAG, Communication, Behavioral/HR) starts from a prior (0.6 if the skill is on the resume, else 0.35 in the session engine). After each answer: `new = m + lr·(score − m)`, where `lr = 0.18·(0.7 + 0.3·difficulty)` when the score is above the current mastery (harder question → larger gain) and `lr = 0.18·(1.3 − 0.2·difficulty)` when below (easier question → larger loss), clipped to [0, 1]. Levels: Beginner < 0.35 ≤ Developing < 0.50 ≤ Intermediate < 0.65 ≤ Advanced < 0.80 ≤ Expert. Before/after values for every answer are stored, so mastery carries across interviews.

## 7. Persistence and comparison
One SQLite file (`data/history.sqlite`, override with `COACH_DB_PATH`) managed by `coach/tracker.py`:
- `sessions` (role, mode, configured difficulty, number of questions, questions completed, average score, readiness, final difficulty, skills practised, start/end time)
- `answers` = responses (question, category, skill, difficulty, answer, timestamp, overall + six dimension scores, claim counts, strengths/weaknesses/missing/suggestions, improved answer, difficulty before/after and reason, skill mastery before/after/change, full evaluation JSON)
- `evidence` (section, page, text, retrieval score, rerank score) and `claims` (claim, status, explanation) linked to each response
- `mastery_events` (skill before/after per answer)
Each answer is saved the moment it is submitted and the session aggregates are refreshed, so history survives a closed browser or restarted server. Older databases are migrated in place and back-filled from stored evaluations (unknown fields stay empty).
`coach/history.py` offers read-only views: session list and replay, comparison of two sessions (overall score, six dimensions, readiness, final difficulty, questions completed, with ↑ / → / ↓), skill comparison for all ten tracked skills, trends (score, dimensions, readiness, mastery per interview), question-level filters, and repeated weaknesses (≥3 answers in ≥2 interviews with average below 60/100, repeatedly missed concepts, repeated unsupported claims). "No major change" means the difference is within one standard error of the answers' variation (or equal displayed values when there are too few answers).

## 8. Honest limitations to state in the report
Synthetic/hand-authored data only; no real external dataset; no human evaluation yet (framework and 100-answer template prepared, labels not collected); heuristic answer scoring not validated against humans; NLI, SBERT, faster-whisper and real-LLM generation implemented but untested; adaptive engine validated by simulation; single-user local app without deployment packaging.
