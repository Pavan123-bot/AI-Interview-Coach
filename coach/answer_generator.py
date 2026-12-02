"""Evidence-grounded answer generation (RAG).

Default mode is fully offline and *extractive*: personal statements are assembled only from retrieved resume
evidence, general concepts come from the question's reference key points, and anything the resume cannot
support is replaced by an honest bridge sentence instead of an invented claim.

Optional LLM mode: set ``ANTHROPIC_API_KEY`` (and ``pip install anthropic``) to let an LLM write the answer
from the same retrieved evidence.  The claim detector is run on LLM output exactly as on offline output.
"""
from __future__ import annotations
from . import config
import os
import re
from dataclasses import dataclass, field
from .taxonomy import extract_skills, are_related
from .resume_parser import CandidateProfile
from .job_parser import JobProfile
from .retriever import EvidenceRetriever
from .synth import disp

_STAR_RE = re.compile(r"^\W*(?:[-*•]\s*)?")
_SPLIT_RESULT = re.compile(r";\s*|,?\s+(?=(?:that|which)\s+(?:reduced|improved|increased|cut|saved|boosted|raised|lowered))|,\s*(?=(?:resulting in|leading to|achieving|reducing|improving|increasing|saving|cutting|reaching))", re.I)


def split_action_result(bullet: str):
    """Split a resume bullet into (action, result) when it contains a result clause; result may be ''."""
    parts = [p.strip(" .") for p in _SPLIT_RESULT.split(bullet.strip()) if p and p.strip(" .")]
    if len(parts) >= 2 and re.search(r"\d|reduc|improv|increas|sav|cut|achiev|deliver", parts[-1], re.I):
        return ". ".join(parts[:-1]), parts[-1]
    return bullet.strip(" ."), ""


@dataclass
class GeneratedAnswer:
    text: str
    mode: str
    used_evidence: list = field(default_factory=list)   # evidence texts used
    gaps: list = field(default_factory=list)            # things the resume could not support
    parts: dict = field(default_factory=dict)           # STAR parts etc.
    prompt: str = ""
    evidence: list = field(default_factory=list)        # retrieved + reranked evidence (text, section, page, retrieval_score, rerank_score)


def _first_person(bullet: str) -> str:
    b = _STAR_RE.sub("", bullet.strip()).rstrip(".")
    if not b:
        return b
    if re.match(r"^(I|My|We|Our)\b", b):
        return b
    w = b.split()[0]
    if w.lower().endswith(("ed", "t")) or w.lower() in {"built", "led", "ran", "wrote", "made", "led", "cut", "won", "set", "drove", "grew"}:
        return "I " + b[0].lower() + b[1:]
    return "I worked on " + b[0].lower() + b[1:]


def _kp(question: dict):
    kp = question.get("key_points") or ""
    return [p.strip() for p in str(kp).split(";") if p.strip()]


def _skill_evidence(ret: EvidenceRetriever, profile: CandidateProfile, skill: str, question_text: str, k=2):
    """Resume lines that mention the skill (exact skill only), best experience/project lines first."""
    exact = [e for e in profile.evidence if skill in e.skills and e.text != e.heading]
    if not exact:
        return []
    ranked = {id(h["evidence"]): h["score"] for h in ret.retrieve(f"{question_text} {skill}", k=len(ret.items), skill=skill)}
    sec_rank = {"experience": 0, "projects": 0, "summary": 1}
    exact.sort(key=lambda e: (sec_rank.get(e.section, 2), -ranked.get(id(e), 0)))
    exact = [e for e in exact if e.section in ("experience", "projects")] or exact[:1]
    return [dict(evidence=e, score=ranked.get(id(e), 0)) for e in exact[:k]]


_EXPAND = [
    (r"\b(led|lead|leader|leadership|initiative|ownership|mentor\w*)\b", "led mentored managed owned initiative team"),
    (r"conflict|disagree|difficult (?:person|colleague|stakeholder|customer)|stakeholder|client", "collaborated aligned resolved stakeholders team"),
    (r"deadline|pressure|priorit|multiple priorities", "delivered automated deadline"),
    (r"\blearn\w*|new technology|adapt\w*", "learned built adopted new"),
    (r"fail|mistake|did not go|not go as planned|wrong", "fixed debugged improved issue"),
    (r"communicat|non-technical|persuad|influenc|convince", "presented documented stakeholders explained"),
    (r"improv\w* a process|saved|efficien|cost|automat", "automated improved reduced cut saved"),
    (r"complex|challeng|hardest", "built designed optimised pipeline model"),
    (r"feedback|criticism", "reviews improved"),
]


def expand_query(text: str) -> str:
    """Query expansion for behavioural questions: adds the verbs a matching resume bullet would use."""
    extra = [terms for pat, terms in _EXPAND if re.search(pat, text, re.I)]
    return text + " " + " ".join(extra) if extra else text


def generate_answer(question: dict, profile: CandidateProfile, job: JobProfile | None = None,
                    retriever: EvidenceRetriever | None = None, fit: dict | None = None, use_llm: bool | None = None) -> GeneratedAnswer:
    ret = retriever or EvidenceRetriever(profile)
    qtype = question.get("type", "technical")
    qtext = question["question"]
    if use_llm is None:
        use_llm = bool(config.anthropic_api_key())
    hits = ret.retrieve_reranked(expand_query(qtext) if qtype in ("behavioral", "project") else qtext, k=5, n_initial=12, qtype=qtype, keypoints=_kp(question),
                                 skill=question.get("skill") if qtype in ("technical", "scenario") else None,
                                 section_bias={"experience": 0.1, "projects": 0.1} if qtype in ("project", "behavioral") else None,
                                 weights=(0.55, 0.20, 0.25) if qtype in ("behavioral", "project") else (0.40, 0.35, 0.25))   # expanded behavioural queries are lexical
    if use_llm:
        try:
            ans = _llm_answer(question, profile, job, hits)
            if ans:
                ans.evidence = _evidence_dicts(hits)
                return ans
        except Exception:
            pass
    fn = {"technical": _technical, "behavioral": _behavioral, "project": _project, "hr": _hr, "scenario": _scenario}.get(qtype, _technical)
    out = fn(question, profile, job, ret, hits, fit)
    out.evidence = _evidence_dicts(hits)
    return out


def _evidence_dicts(hits) -> list:
    return [dict(text=h["text"], section=h["section"], page=h["page"], retrieval_score=round(float(h["retrieval_score"]), 3),
                 rerank_score=round(float(h["rerank_score"]), 3), rank=h["final_rank"]) for h in hits]


# ------------------------------------------------------------------ technical
def _technical(q, profile, job, ret, hits, fit):
    skill, kps = q.get("skill", ""), _kp(q)
    sentences, used, gaps = [], [], []
    if q.get("reference_answer"):
        sentences.append(q["reference_answer"])
    elif kps:
        head = kps[0]
        rest = kps[1:4]
        intro = f"In short, regarding {disp(skill)}: {head}"
        if rest:
            intro += "; " + "; ".join(rest)
        sentences.append(intro + ".")
        if len(kps) > 4:
            sentences.append("Other points worth mentioning: " + "; ".join(kps[4:7]) + ".")
    ev = _skill_evidence(ret, profile, skill, q["question"])
    if ev:
        for h in ev:
            e = h["evidence"]
            used.append(e.text)
            ctx = f" while working on {e.heading}" if e.heading and e.section == "projects" else (f" at {_split_heading(e.heading)[1]}" if e.heading and e.section == "experience" and _split_heading(e.heading)[1] != e.heading.strip() else "")
            sentences.append(f"{_first_person(e.text)}{ctx}." if not ctx or e.text != e.heading else _first_person(e.text) + ".")
    else:
        gaps.append(skill)
        if skill in profile.skills:
            sentences.append(f"I have listed {disp(skill)} among my skills.")
        else:
            sentences.append(f"I have not used {disp(skill)} directly in my projects yet, and I am keen to build real experience with it.")
            rel = [s for s in profile.skills if are_related(skill, s)]
            if rel:
                sentences.append(f"I do have experience with {', '.join(disp(r) for r in rel[:2])}, which is related.")
    return GeneratedAnswer(" ".join(sentences), "offline-extractive", used, gaps)


# ------------------------------------------------------------------ scenario
_ORDINAL = ["First", "Then", "Next", "After that", "Finally"]


def _scenario(q, profile, job, ret, hits, fit):
    """General, non-personal approach built from the reference key points + (only if it exists) one real resume line on the same skill."""
    skill, kps = q.get("skill", ""), _kp(q)
    sentences, used, gaps = [], [], []
    if kps:
        steps = [f"{_ORDINAL[min(i, len(_ORDINAL) - 1)]}, {k}" for i, k in enumerate(kps[:5])]
        sentences.append("My approach would be step by step. " + ". ".join(steps) + ".")
    ev = _skill_evidence(ret, profile, skill, q["question"])
    if ev:
        e = ev[0]["evidence"]; used.append(e.text)
        sentences.append(f"This connects to my own work: {_first_person(e.text)}.")
    else:
        gaps.append(skill)
        sentences.append(f"I have not faced exactly this situation with {disp(skill)} in my projects, so I would apply this approach and check each step with data.")
    return GeneratedAnswer(" ".join(sentences), "offline-scenario", used, gaps)


# ------------------------------------------------------------------ behavioral (STAR)
_DATES = re.compile(r"\s*[|,(]?\s*(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?(?:19|20)\d{2}\s*[-–to]+\s*(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+)?(?:(?:19|20)\d{2}|present|current)\)?\s*$", re.I)


def _split_heading(h):
    """'Role - Company (dates)', 'Role, Company | dates' or 'Role at Company' -> (role, company)."""
    h = _DATES.sub("", h.strip()).strip(" |,-()")
    h = re.sub(r"\(.*?\)", "", h).strip()
    if " - " in h:
        role, rest = h.split(" - ", 1)
        return role.strip(), rest.strip()
    m = re.match(r"^(.+?)\s+at\s+(.+)$", h, re.I)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    if "," in h:
        role, rest = h.split(",", 1)
        return role.strip(), rest.split("|")[0].strip()
    return "", h


def _behavioral(q, profile, job, ret, hits, fit):
    cand = [h for h in hits if h["evidence"].section in ("experience", "projects") and h["evidence"].text != h["evidence"].heading
            and not _TECH_LINE.match(h["evidence"].text)]
    if not cand:
        cand = [dict(evidence=e) for e in profile.evidence if e.section in ("experience", "projects") and e.text != e.heading and not _TECH_LINE.match(e.text)][:3]
    gaps = []
    if not cand:
        txt = ("Situation: [describe a real situation from your experience]. Task: [what you were responsible for]. "
               "Action: [the steps you personally took]. Result: [measurable outcome]. "
               "(Your resume has no experience or project evidence to build this from, so fill each part with a true example.)")
        return GeneratedAnswer(txt, "offline-star-template", [], ["no experience evidence"], {})
    top = cand[0]["evidence"]                       # best-matching resume bullet for THIS question
    heading = top.heading or ""
    role, org = _split_heading(heading)
    project_ctx = heading if top.section == "projects" else (org or heading)
    bullets = [top]
    action = top
    result = None
    sit = f"Situation: While working on {project_ctx}, [describe the specific challenge from the question in one sentence]" if top.section == "projects" else \
          f"Situation: In my role{(' as ' + role) if role else ''} at {org or 'my previous organisation'}, [describe the specific challenge from the question in one sentence]"
    task = "Task: [state your responsibility in that situation]."
    gaps.append("situation and task details (placeholders)")
    act_txt, res_txt = split_action_result(action.text)
    act = f"Action: {_first_person(act_txt)}."
    if res_txt:
        res_txt = re.sub(r"^(?:that|which)\s+", "", res_txt, flags=re.I)
        gerund = {"cutting": "cut", "reducing": "reduced", "saving": "saved", "improving": "improved", "increasing": "increased", "achieving": "achieved",
                  "reaching": "reached", "delivering": "delivered", "boosting": "boosted", "lowering": "lowered", "raising": "raised", "resulting in": "led to", "leading to": "led to"}
        for g, past in gerund.items():
            if res_txt.lower().startswith(g):
                res_txt = past + res_txt[len(g):]
                break
        res = f"Result: as a result, I {res_txt[0].lower() + res_txt[1:]}." if re.match(r"^(reduced|improved|increased|cut|saved|achieved|delivered|handled|served|boosted|raised|lowered)", res_txt, re.I) else f"Result: {res_txt}."
    else:
        res = "Result: [add the measurable outcome from your own experience, for example time saved or accuracy gained]."
        gaps.append("measurable result")
    used = [b.text for b in {id(x): x for x in bullets + [action]}.values()]
    return GeneratedAnswer("\n".join([sit + ".", task, act, res]), "offline-star", used, gaps,
                           {"situation": sit, "task": task, "action": act, "result": res})


_TECH_LINE = re.compile(r"^\s*(?:tech(?:nologies)?(?:\s+stack)?|tools(?:\s+used)?|stack)\s*:", re.I)


def _real_bullets(project: dict):
    return [b for b in project.get("bullets", []) if not _TECH_LINE.match(b)]


# ------------------------------------------------------------------ project
def _project(q, profile, job, ret, hits, fit):
    projs = profile.projects
    if not projs:
        txt = "I do not have a project listed on my resume to discuss; I would describe a real project and my role in it."
        return GeneratedAnswer(txt, "offline-project", [], ["no projects on resume"])
    # choose project by retrieval hit, else by job relevance
    chosen = None
    for h in hits:
        for p in projs:
            if h["evidence"].heading == p["name"]:
                chosen = p; break
        if chosen:
            break
    if chosen is None and job is not None:
        want = set(job.all_weights)
        chosen = max(projs, key=lambda p: len(want & set(p["skills"])))
    chosen = chosen or projs[0]
    sk = ", ".join(disp(s) for s in chosen["skills"][:5])
    sents = [f"One project I can walk you through is {chosen['name']}."]
    bl = _real_bullets(chosen)
    if bl:
        sents.append(f"{_first_person(bl[0])}.")
    if sk:
        sents.append(f"The main technologies I used were {sk}.")
    for b in bl[1:3]:
        sents.append(f"{_first_person(b)}.")
    if job is not None:
        overlap = [disp(s) for s in chosen["skills"] if s in job.all_weights][:3]
        if overlap:
            sents.append(f"It is relevant to this role because it used {', '.join(overlap)}.")
    gaps = [] if any(re.search(r"\d", b) for b in bl) else ["measurable result"]
    return GeneratedAnswer(" ".join(sents), "offline-project", [b for b in bl], gaps)


# ------------------------------------------------------------------ HR
def _top_skills(profile, job, n=4):
    ranked = sorted(profile.skills, key=lambda s: -(job.all_weights.get(s, 0) * 3 + len(profile.skill_sections.get(s, [])) + profile.skills[s] * 0.1)) if job else \
        sorted(profile.skills, key=lambda s: -(len(profile.skill_sections.get(s, [])) + profile.skills[s] * 0.1))
    return [s for s in ranked if s not in ("communication", "teamwork", "problem solving", "leadership")][:n]


def _hr(q, profile, job, ret, hits, fit):
    qt = q["question"].lower()
    skills = ", ".join(disp(s) for s in _top_skills(profile, job))
    title = job.title if job else "this role"
    best_proj = profile.projects[0] if profile.projects else None
    if job is not None:
        want = set(job.all_weights)
        if profile.projects:
            best_proj = max(profile.projects, key=lambda p: len(want & set(p["skills"])))
    proj_line = (f"A project I am proud of is {best_proj['name']}, where {_first_person(_real_bullets(best_proj)[0])}." if best_proj and _real_bullets(best_proj)
                 else (f"A project I am proud of is {best_proj['name']}." if best_proj else ""))
    exp_line = f"I bring about {profile.years_experience:g} years of experience" if profile.years_experience else "I am an early-career candidate"
    used = [_real_bullets(best_proj)[0]] if best_proj and _real_bullets(best_proj) else []
    matched = [r["skill"] for r in (fit or {}).get("matched", []) if r.get("kind") == "required"][:3]
    if "yourself" in qt:
        txt = f"{exp_line} and my core skills are {skills}. {proj_line} I am looking to apply them as a {title}."
    elif "hire you" in qt or "why should we" in qt:
        txt = (f"My skills line up with what you need: " + (", ".join(disp(m) for m in matched) if matched else skills) + ". "
               f"{proj_line} I learn quickly and I take ownership of results.")
    elif "strength" in qt:
        txt = f"My main strengths are technical depth in {skills} and a habit of finishing what I start. {proj_line}"
    elif "weakness" in qt:
        gap = [r["skill"] for r in (fit or {}).get("missing", []) if r.get("kind") == "required"][:1]
        g = f"I am still building depth in {disp(gap[0])}" if gap else "I sometimes spend too long perfecting details"
        txt = f"{g}, and I am working on it by practising on small projects and asking for feedback."
    elif "company" in qt or "work for" in qt or "products" in qt or "industry" in qt:
        txt = (f"This {title} role matches my background in {skills}. {proj_line} "
               "I am excited about the chance to contribute to your products. [Add one specific fact you have learned about the company here.]")
    elif "five years" in qt or "goal" in qt:
        txt = f"In five years I want to grow from my current skills in {skills} into a role with greater ownership and technical depth, while mentoring others."
    elif "salary" in qt:
        txt = "[Add the market range you found for this role.] My expectation is a fair figure for my skills and experience; I am flexible and care about growth and learning as well."
    elif "pressure" in qt or "deadline" in qt or "prioriti" in qt:
        txt = "I break the work into priorities, communicate early about trade-offs, and focus on the highest-impact tasks first. " + proj_line
    elif "questions for us" in qt or "any questions" in qt:
        txt = "Yes. I would like to know what success looks like in the first six months, how the team is structured, and what learning opportunities exist."
    else:
        kp = _kp(q)
        txt = ("A good answer covers: " + "; ".join(kp[:3]) + ". " if kp else "") + f"{proj_line} My background in {skills} supports this."
    return GeneratedAnswer(re.sub(r"\s+", " ", txt).strip(), "offline-hr", used, [])


# ------------------------------------------------------------------ optional LLM
def _build_prompt(q, profile, job, hits):
    ev = "\n".join(f"- {h['evidence'].text}" for h in hits)
    jd = (", ".join(list(job.required)[:10])) if job else "n/a"
    star = " Use the STAR structure (Situation, Task, Action, Result)." if q.get("type") == "behavioral" else ""
    return (f"You are an interview coach. Answer the interview question in the first person using ONLY facts in the EVIDENCE list for any "
            f"statement about the candidate. Do not invent employers, tools, numbers, degrees or years. If evidence is missing, say so honestly "
            f"instead of inventing it. General technical explanations are allowed.{star}\n\nQUESTION: {q['question']}\n\nEVIDENCE:\n{ev}\n\n"
            f"TARGET JOB SKILLS: {jd}\n\nWrite a 80-150 word answer.")


def _llm_answer(q, profile, job, hits):  # pragma: no cover - needs API key + network
    import anthropic
    prompt = _build_prompt(q, profile, job, hits)
    client = anthropic.Anthropic()
    msg = client.messages.create(model=config.LLM_MODEL, max_tokens=500, messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
    return GeneratedAnswer(text, "llm", [h["evidence"].text for h in hits], [], prompt=prompt) if text else None
