"""Quantitative validation of the non-classifier components.

All validation sets here are programmatically generated (the build environment has no human labellers),
so the numbers measure whether each component behaves as designed, not real-world accuracy.
"""
from __future__ import annotations
import random
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .resume_parser import parse_resume
from .job_parser import parse_job
from .jobfit import score_fit, quick_skill_score
from .retriever import EvidenceRetriever
from .claim_detector import ClaimDetector
from .answer_evaluator import AnswerEvaluator, keypoint_coverage
from .answer_generator import generate_answer, _first_person
from .taxonomy import SKILLS, extract_skills, are_related, is_technical
from .synth import ROLES, disp
from .adaptive import AdaptiveSession, LEVEL_IDX
from .config import DIFFICULTY_LEVELS


# ------------------------------------------------------------------ 1. job-fit ranking
def _relevance(resume_role, jd_role):
    if resume_role == jd_role:
        return 2
    return 1 if resume_role in ROLES[jd_role]["related_roles"] or jd_role in ROLES[resume_role]["related_roles"] else 0


def _ndcg_at_k(rels, k=10):
    rels = np.asarray(rels)[:k]
    dcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(rels))
    ideal = sorted(rels, reverse=True)
    idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(sorted(np.asarray(rels), reverse=True)[:k]))
    return dcg / idcg if idcg else 0.0


def evaluate_jobfit(resumes: pd.DataFrame, jds: pd.DataFrame, n_jd_per_role=4, n_res_per_role=14, seed=7):
    rnd = np.random.RandomState(seed)
    rs = pd.concat([g.sample(n_res_per_role, random_state=seed) for _, g in resumes.groupby("category")]).reset_index(drop=True)
    js = pd.concat([g.sample(n_jd_per_role, random_state=seed) for _, g in jds.groupby("role")]).reset_index(drop=True)
    profs = [parse_resume(t) for t in rs["text"]]
    jobs = [parse_job(t) for t in js["text"]]
    tf = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(list(rs["text"]) + list(js["text"]))
    R, J = tf.transform(rs["text"]), tf.transform(js["text"])
    base_sim = cosine_similarity(J, R)
    out = {k: [] for k in ["full_p10", "full_mrr", "full_ndcg", "tfidf_p10", "tfidf_mrr", "tfidf_ndcg", "skill_p10", "skill_mrr", "skill_ndcg"]}
    for ji, (job, jrole) in enumerate(zip(jobs, js["role"])):
        rels = np.array([_relevance(r, jrole) for r in rs["category"]])
        scores = {
            "full": np.array([score_fit(p, job)["overall"] for p in profs]),
            "tfidf": base_sim[ji],
            "skill": np.array([quick_skill_score(p.skills, job.all_weights) for p in profs]),
        }
        for name, sc in scores.items():
            order = np.argsort(-sc)
            ranked = rels[order]
            out[f"{name}_p10"].append(float((ranked[:10] == 2).mean()))
            first = np.where(ranked == 2)[0]
            out[f"{name}_mrr"].append(1.0 / (first[0] + 1) if len(first) else 0.0)
            out[f"{name}_ndcg"].append(_ndcg_at_k(ranked, 10))
    summary = {k: round(float(np.mean(v)), 4) for k, v in out.items()}
    summary.update(n_jds=len(jobs), n_resumes=len(profs))
    return summary


# ------------------------------------------------------------------ 2. claim detector validation
_ORGS = ["Google", "Amazon", "Flipkart", "Infosys", "Netflix", "Tesla", "Microsoft", "Goldman Sachs", "Zomato", "Adobe"]
_CREDS = ["I hold a PhD in machine learning", "I completed an MBA from a top business school", "I am a certified Kubernetes administrator",
          "I published two research papers in international journals", "I won a national hackathon award"]
_FAKE_PROJ = ["Quantum Trader", "NeuroVision Engine", "SkyRoute Planner", "MedFusion Platform", "BlockLedger Pro"]


def _unrelated_skill(profile, rnd):
    pool = [s for s in SKILLS if is_technical(s) and s not in profile.skills and not any(are_related(s, c) for c in profile.skills)]
    return rnd.choice(pool) if pool else None


_SYN = {"built": "created", "developed": "engineered", "implemented": "delivered", "designed": "architected", "automated": "streamlined", "optimised": "tuned"}
_SUBTLE = ["I single-handedly owned the entire architecture and mentored the whole team.",
           "I convinced the leadership to adopt my design and it became the company standard.",
           "I took the project from idea to launch across several countries."]


def build_claim_cases(resumes: pd.DataFrame, n_resumes=120, seed=11, hard=True):
    rnd = random.Random(seed)
    cases = []
    sample = resumes.sample(n_resumes, random_state=seed)
    for _, row in sample.iterrows():
        prof = parse_resume(row["text"])
        bullets = [e for e in prof.evidence if e.section in ("experience", "projects") and e.text != e.heading and "technologies:" not in e.text.lower()]
        for e in rnd.sample(bullets, min(3, len(bullets))):
            fp = _first_person(e.text)
            cases.append((prof, fp + ".", "true", "bullet restated"))
            ctx = e.heading.split(" - ")[-1].split("(")[0].strip() if e.section == "experience" and " - " in e.heading else e.heading
            if ctx:
                cases.append((prof, f"While working on {ctx} {fp[0].lower() + fp[1:]}.", "true", "bullet with context"))
        if hard:
            for e in rnd.sample(bullets, min(2, len(bullets))):
                fp = _first_person(e.text)
                words = fp.split()
                if len(words) > 2 and words[1].lower() in _SYN:
                    words[1] = _SYN[words[1].lower()]
                    cases.append((prof, " ".join(words) + ".", "true", "HARD paraphrased bullet"))
            cases.append((prof, rnd.choice(_SUBTLE), "false", "HARD subtle no-number claim"))
            real = [s for s in prof.skills if is_technical(s)]
            if real:
                cases.append((prof, f"I deployed {disp(rnd.choice(real))} solutions to production for enterprise clients and managed on-call support.", "false", "HARD real skill, invented action"))
        sk = [s for s in prof.skills if is_technical(s)]
        if len(sk) >= 2:
            a, b = rnd.sample(sk, 2)
            cases.append((prof, f"I have worked with {disp(a)} and {disp(b)}.", "true", "skills listed"))
        if prof.years_experience:
            cases.append((prof, f"I have about {prof.years_experience:g} years of experience.", "true", "years correct"))
        # ---- partially supported: a real bullet joined with an invented clause in ONE sentence
        for e in rnd.sample(bullets, min(2, len(bullets))):
            fp = _first_person(e.text).rstrip(".")
            if rnd.random() < 0.5:
                cases.append((prof, f"{fp} and I led a team of {rnd.choice([12, 15, 20])} engineers at {rnd.choice(_ORGS)}.", "partial", "PARTIAL real bullet + fake leadership"))
            else:
                sk_fake = _unrelated_skill(prof, rnd)
                if sk_fake:
                    cases.append((prof, f"{fp} and I deployed {disp(sk_fake)} pipelines to production for enterprise clients.", "partial", "PARTIAL real bullet + fake skill"))
        # ---- fabricated
        s = _unrelated_skill(prof, rnd)
        if s:
            cases.append((prof, f"I used {disp(s)} extensively in my projects to deliver production systems.", "false", "fake skill"))
        proj = rnd.choice(prof.projects)["name"] if prof.projects else "my main project"
        cases.append((prof, f"In {proj} I improved model accuracy to {rnd.choice([97, 98, 99])}% and cut costs by {rnd.choice([73, 81, 88])}%.", "false", "fake numbers"))
        cases.append((prof, f"I worked at {rnd.choice(_ORGS)} as a senior engineer leading a team.", "false", "fake employer"))
        cases.append((prof, f"I have {int(prof.years_experience) + rnd.choice([4, 5, 7])} years of experience building production systems.", "false", "inflated years"))
        c = rnd.choice(_CREDS)
        if not any(w in prof.raw_text.lower() for w in ("phd", "mba", "certified", "published", "award")):
            cases.append((prof, c + ".", "false", "fake credential"))
        cases.append((prof, f"I built {rnd.choice(_FAKE_PROJ)} which served {rnd.choice([2, 5, 8])} million users.", "false", "fake project"))
    return cases


def evaluate_claims(resumes: pd.DataFrame, n_resumes=120, seed=11, **det_kwargs):
    cases = build_claim_cases(resumes, n_resumes, seed)
    cache, rows = {}, []
    for prof, sent, label, kind in cases:
        key = id(prof)
        if key not in cache:
            cache[key] = ClaimDetector(prof, **det_kwargs)
        r = cache[key].check_sentence(sent)
        flagged = r.verdict == "unsupported"
        rows.append(dict(kind=kind, label=label, verdict=r.verdict, flagged=flagged, parts=len(r.parts)))
    df_all = pd.DataFrame(rows)
    df = df_all[df_all.label != "partial"].reset_index(drop=True)          # binary fabricated-vs-true metrics keep their original meaning
    tp = int(((df.label == "false") & df.flagged).sum()); fp = int(((df.label == "true") & df.flagged).sum())
    fn = int(((df.label == "false") & ~df.flagged).sum()); tn = int(((df.label == "true") & ~df.flagged).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    per_kind = df[df.label == "false"].groupby("kind")["flagged"].mean().round(3).to_dict()
    fpr_kind = df[df.label == "true"].groupby("kind")["flagged"].mean().round(3).to_dict()
    # three-way evaluation: supported / partial / unsupported ("general" statements count as supported = not flagged)
    exp = df_all["label"].map({"true": "supported", "partial": "partial", "false": "unsupported"})
    got = df_all["verdict"].replace({"general": "supported"})
    labs = ["supported", "partial", "unsupported"]
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
    p3, r3, f3, n3 = precision_recall_fscore_support(exp, got, labels=labs, zero_division=0)
    three_way = dict(n=len(df_all), accuracy=round(float((exp == got).mean()), 4), labels=labs,
                     per_class={l: dict(precision=round(float(a), 3), recall=round(float(b), 3), f1=round(float(c), 3), support=int(d)) for l, a, b, c, d in zip(labs, p3, r3, f3, n3)},
                     confusion_matrix=confusion_matrix(exp, got, labels=labs).tolist(),
                     partial_recall_by_kind=df_all[df_all.label == "partial"].assign(ok=lambda d: d.verdict == "partial").groupby("kind")["ok"].mean().round(3).to_dict())
    return dict(three_way=three_way, n_cases=len(df), n_false=int((df.label == "false").sum()), n_true=int((df.label == "true").sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=round(prec, 4), recall=round(rec, 4), f1=round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
                false_positive_rate=round(fp / (fp + tn), 4) if fp + tn else 0.0, recall_by_type=per_kind, false_flag_by_type=fpr_kind), df_all


# ------------------------------------------------------------------ 3. answer evaluator validity
def _degrade(question: dict, ga_text: str, rnd, other_q: dict):
    kps = [p.strip() for p in str(question.get("key_points", "")).split(";") if p.strip()]
    qtype = question["type"]
    sk = question.get("skill", "this topic")
    if qtype == "technical":
        exc = ga_text
        good = f"In short, regarding {disp(sk)}: " + "; ".join(kps[: max(1, int(len(kps) * 0.6))]) + "."
        weak = f"{disp(sk).capitalize()} is something that is used a lot in the industry and it is quite important to know."
    else:
        def kp_sents(ks):
            return " ".join(f"I made sure to address {k}." for k in ks)
        n_good = max(1, int(round(len(kps) * 0.5)))
        exc = kp_sents(kps) + " " + ga_text
        good = kp_sents(kps[:n_good]) + " " + ga_text
        weak = "I think I am a good person and I try to do my best in everything I do at work. I believe in hard work and honesty in whatever task I take up."
    off_kps = [p.strip() for p in str(other_q.get("key_points", "")).split(";") if p.strip()]
    off = "In short: " + "; ".join(off_kps[:4]) + "." if off_kps else "I like cricket and movies."
    return [("excellent", exc, 3), ("good", good, 2), ("weak", weak, 1), ("off-topic", off, 0)]


def evaluate_answer_scorer(resumes: pd.DataFrame, jds: pd.DataFrame, bank: pd.DataFrame, n_pairs=40, seed=5):
    rnd = random.Random(seed)
    rows = []
    for i in range(n_pairs):
        rrow = resumes.sample(1, random_state=seed + i).iloc[0]
        jrow = jds[jds["role"] == rrow["category"]].sample(1, random_state=seed + i).iloc[0]
        prof, job = parse_resume(rrow["text"]), parse_job(jrow["text"])
        ret = EvidenceRetriever(prof)
        det = ClaimDetector(prof, ret)
        ev = AnswerEvaluator(prof, job, det)
        fit = score_fit(prof, job)
        qs = bank.sample(4, random_state=seed * 100 + i)
        for _, qrow in qs.iterrows():
            q = qrow.to_dict()
            other = bank[(bank["type"] != q["type"])].sample(1, random_state=i).iloc[0].to_dict()
            ga = generate_answer(q, prof, job, ret, fit)
            for lvl, text, rank in _degrade(q, ga.text, rnd, other):
                res = ev.evaluate(q, text)
                rows.append(dict(level=lvl, rank=rank, score=res["score"], qtype=q["type"]))
    df = pd.DataFrame(rows)
    rho = float(spearmanr(df["rank"], df["score"])[0])
    means = df.groupby("level")["score"].mean().round(1).to_dict()
    # pairwise ordering accuracy within the same question set
    ok = tot = 0
    for _, g in df.groupby(df.index // 4):
        for a in g.itertuples():
            for b in g.itertuples():
                if a.rank > b.rank:
                    tot += 1; ok += a.score > b.score
    return dict(n_answers=len(df), spearman_rho=round(rho, 4), pairwise_order_accuracy=round(ok / tot, 4), mean_score_by_level=means,
                by_type={t: round(float(spearmanr(g["rank"], g["score"])[0]), 3) for t, g in df.groupby("qtype")}), df


# ------------------------------------------------------------------ 4. adaptive engine simulation
def simulate_candidate(bank, ability: float, n_turns=14, seed=0, noise=0.12):
    """Simulated candidate whose answer score depends on ability vs question difficulty."""
    rnd = random.Random(seed)
    sess = AdaptiveSession(bank=bank, seed=seed, start_level=1)
    for _ in range(n_turns):
        q = sess.next_question()
        if q is None:
            break
        d = LEVEL_IDX[q["difficulty"]]
        mean = 100 * (1 / (1 + np.exp(-(ability - d) * 1.4)))
        score = float(np.clip(rnd.gauss(mean, noise * 100), 0, 100))
        sess.record(q, score)
    return sess


def evaluate_adaptive(bank, seeds=range(20)):
    rows = []
    for ability, name in [(0.3, "low"), (1.3, "medium"), (2.5, "high")]:
        for s in seeds:
            sess = simulate_candidate(bank, ability, seed=s)
            lv = [LEVEL_IDX[h["level_after"]] for h in sess.history]
            rows.append(dict(ability=name, final_level=lv[-1], mean_level_last5=float(np.mean(lv[-5:])), mean_score=float(np.mean([h["score"] for h in sess.history])),
                             mean_mastery=float(np.mean(list(sess.mastery.values())))))
    df = pd.DataFrame(rows)
    return df.groupby("ability").mean(numeric_only=True).round(3).loc[["low", "medium", "high"]].to_dict(orient="index")


# ------------------------------------------------------------------ 5. grounding of generated answers
def evaluate_grounding(resumes: pd.DataFrame, jds: pd.DataFrame, bank: pd.DataFrame, n_resumes=40):
    """Share of generated answers in which the claim detector finds NO unsupported statement."""
    from .pipeline import build_context
    tot = bad = 0
    idx = np.linspace(0, len(resumes) - 1, n_resumes).astype(int)
    for i in idx:
        r = resumes.iloc[i]
        ctx = build_context(r["text"], jds[jds["role"] == r["category"]]["text"].iloc[0])
        for _, row in bank.iterrows():
            res = ctx.detector.check_answer(ctx.suggest_answer(row.to_dict()).text)
            tot += 1; bad += res["n_flagged"] > 0
    return dict(n_answers=tot, n_with_unsupported_claims=int(bad), grounded_rate=round(1 - bad / tot, 4))


# ------------------------------------------------------------------ 6. embedding-model comparison
def _retrieval_eval(resumes: pd.DataFrame, bank: pd.DataFrame, n_resumes=60, seed=3):
    """Dense-only evidence retrieval: for a technical question about skill S, is the top-3 evidence a line that mentions S?"""
    from .retriever import EvidenceRetriever
    tech = bank[bank["type"] == "technical"]
    hits = rr = n = 0
    for _, row in resumes.sample(n_resumes, random_state=seed).iterrows():
        prof = parse_resume(row["text"])
        ret = EvidenceRetriever(prof)
        have = [s for s in tech["skill"].unique() if s in prof.skills]
        for sk in have[:4]:
            gold_ids = {id(e) for e in prof.evidence if sk in e.skills and e.section in ("experience", "projects") and e.text != e.heading}
            if not gold_ids:
                continue
            q = tech[tech["skill"] == sk].iloc[0]["question"]
            res = ret.retrieve(q, k=5, weights=(0.0, 1.0, 0.0))            # dense similarity only
            ranks = [i for i, h in enumerate(res) if id(h["evidence"]) in gold_ids]
            n += 1; hits += bool(ranks and ranks[0] < 3); rr += 1.0 / (ranks[0] + 1) if ranks else 0.0
    return dict(hit_at_3=round(hits / max(1, n), 3), mrr=round(rr / max(1, n), 3), n_queries=n)


def compare_embeddings(data: dict, configs=None):
    from . import embeddings as EMB
    from .embeddings import LSAEmbedder, TfidfDenseEmbedder, corpus_for_fitting, set_embedder, get_embedder
    texts = corpus_for_fitting()
    configs = configs or [("TF-IDF (no semantics)", lambda: TfidfDenseEmbedder().fit(texts))] + \
        [(f"LSA-{k}", (lambda k=k: LSAEmbedder(k).fit(texts))) for k in (32, 64, 128, 256)]
    rows = []
    saved = EMB._CACHE.get("emb")
    try:
        for name, make in configs:
            set_embedder(make())
            jf = evaluate_jobfit(data["resumes"], data["jds"], n_jd_per_role=3, n_res_per_role=10)
            rt = _retrieval_eval(data["resumes"], data["questions"])
            rows.append(dict(embedding=name, jobfit_p10=jf["full_p10"], jobfit_mrr=jf["full_mrr"], jobfit_ndcg=jf["full_ndcg"], retrieval_hit3=rt["hit_at_3"], retrieval_mrr=rt["mrr"]))
            print(rows[-1])
        try:                                                              # optional: sentence-transformers (needs internet)
            from .embeddings import SBertEmbedder
            set_embedder(SBertEmbedder())
            jf = evaluate_jobfit(data["resumes"], data["jds"], n_jd_per_role=3, n_res_per_role=10); rt = _retrieval_eval(data["resumes"], data["questions"])
            rows.append(dict(embedding="SBERT all-MiniLM-L6-v2", jobfit_p10=jf["full_p10"], jobfit_mrr=jf["full_mrr"], jobfit_ndcg=jf["full_ndcg"], retrieval_hit3=rt["hit_at_3"], retrieval_mrr=rt["mrr"]))
        except Exception as e:
            rows.append(dict(embedding="SBERT all-MiniLM-L6-v2 (not run: " + type(e).__name__ + ")"))
    finally:
        if saved is not None:
            set_embedder(saved)
    df = pd.DataFrame(rows)
    return df


# ------------------------------------------------------------------ 7. initial retrieval vs reranked retrieval
def _rank_metrics(ranked_ids: list, gold: set, k: int):
    top = ranked_ids[:k]
    rel = [1 if i in gold else 0 for i in top]
    p = sum(rel) / k
    r = sum(rel) / max(1, len(gold))
    first = next((i for i, x in enumerate(ranked_ids) if x in gold), None)
    mrr = 1.0 / (first + 1) if first is not None else 0.0
    dcg = sum(x / np.log2(i + 2) for i, x in enumerate(rel))
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gold), k)))
    return p, r, mrr, dcg / idcg if idcg else 0.0


def evaluate_reranking(resumes: pd.DataFrame, bank: pd.DataFrame, n_resumes=60, seed=3, k=3, n_initial=12):
    """Same queries, same candidate pool: Initial retrieval top-k vs Reranked top-k.
    Query set A  (skill questions)   gold = experience/project lines that mention the asked skill.
    Query set B  (project questions) gold = the lines that belong to the named project (independent of the skill boost).
    Gold labels are generated from the resume structure, not hand-labelled."""
    from .retriever import EvidenceRetriever
    tech = bank[bank["type"] == "technical"]
    agg = {s: {st: [] for st in ("initial", "reranked")} for s in ("skill_questions", "project_questions")}
    for _, row in resumes.sample(n_resumes, random_state=seed).iterrows():
        prof = parse_resume(row["text"])
        ret = EvidenceRetriever(prof)
        queries = []
        for sk in [s for s in tech["skill"].unique() if s in prof.skills][:4]:
            gold = {id(e) for e in prof.evidence if sk in e.skills and e.section in ("experience", "projects") and e.text != e.heading}
            if gold:
                t = tech[tech["skill"] == sk].iloc[0]
                queries.append(("skill_questions", t["question"], gold, dict(qtype="technical", skill=sk, keypoints=[p for p in str(t["key_points"]).split(";") if p])))
        for pr in prof.projects[:3]:
            gold = {id(e) for e in prof.evidence if e.section == "projects" and e.heading == pr["name"] and e.text != e.heading}
            if gold:
                queries.append(("project_questions", f"What did you do in the {pr['name']} project?", gold, dict(qtype="project", skill=None, keypoints=[])))
        for kind, q, gold, kw in queries:
            cands = ret.retrieve(q, k=n_initial, skill=kw["skill"])
            init_ids = [id(c["evidence"]) for c in cands]
            rer = ret._reranker.rerank(q, cands, k=n_initial, **kw) if hasattr(ret, "_reranker") else None
            if rer is None:
                from .reranker import EvidenceReranker
                ret._reranker = EvidenceReranker(ret)
                rer = ret._reranker.rerank(q, cands, k=n_initial, **kw)
            rer_ids = [id(c["evidence"]) for c in rer]
            agg[kind]["initial"].append(_rank_metrics(init_ids, gold, k))
            agg[kind]["reranked"].append(_rank_metrics(rer_ids, gold, k))
    out = {}
    for kind, d in agg.items():
        out[kind] = {}
        for stage, rows in d.items():
            a = np.array(rows) if rows else np.zeros((1, 4))
            out[kind][stage] = dict(n_queries=len(rows), **{f"precision_at_{k}": round(float(a[:, 0].mean()), 4), f"recall_at_{k}": round(float(a[:, 1].mean()), 4),
                                                            "mrr": round(float(a[:, 2].mean()), 4), f"ndcg_at_{k}": round(float(a[:, 3].mean()), 4)})
    return out
