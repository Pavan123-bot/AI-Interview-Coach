"""Job-description parsing: required vs preferred skills with importance weights."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from .text_utils import normalize
from .taxonomy import extract_skills

_REQ_HEAD = re.compile(r"^(requirements?|required (?:skills|qualifications)|must have|what you(?:'ll)? need|qualifications|skills required|key skills)\b", re.I)
_PREF_HEAD = re.compile(r"^(preferred|nice to have|good to have|bonus|plus|desired|preferred qualifications|preferred skills)\b", re.I)
_RESP_HEAD = re.compile(r"^(responsibilit|what you(?:'ll)? do|duties|role)", re.I)
_OTHER_HEAD = re.compile(r"^(about|education|benefits|perks|company|who we are|how to apply)\b", re.I)
_YEARS = re.compile(r"(\d+)\s*\+?\s*(?:-\s*\d+\s*)?(?:years?|yrs?)", re.I)

ROLE_KEYWORDS = {
    "Data Scientist": ["data scientist"], "Machine Learning Engineer": ["machine learning engineer", "ml engineer", "ai engineer"],
    "Data Analyst": ["data analyst", "bi analyst", "analytics"], "Backend Developer": ["backend", "back-end", "java developer"],
    "Frontend Developer": ["frontend", "front-end", "ui developer"], "Full Stack Developer": ["full stack", "full-stack", "fullstack"],
    "DevOps Engineer": ["devops", "site reliability", "sre", "cloud engineer"], "Business Analyst": ["business analyst"],
}


@dataclass
class JobProfile:
    raw_text: str
    title: str = "Target Role"
    role_family: str = ""
    required: dict = field(default_factory=dict)    # skill -> weight
    preferred: dict = field(default_factory=dict)
    mentioned: dict = field(default_factory=dict)
    years_required: float = 0.0
    responsibilities: list = field(default_factory=list)

    @property
    def all_weights(self):
        w = {}
        for d in (self.mentioned, self.preferred, self.required):
            w.update(d)
        return w


def parse_job(text: str) -> JobProfile:
    text = normalize(text)
    jp = JobProfile(raw_text=text)
    lines = text.split("\n")
    # title
    m = re.search(r"(?:hiring|looking for|seeking|opening for)\s+(?:an?\s+)?([A-Za-z/ \-]{3,50}?)(?:[.,\n]| to | with | who )", text, re.I)
    if m:
        jp.title = m.group(1).strip()
    elif lines:
        jp.title = lines[0][:60]
    low = text.lower()
    for fam, kws in ROLE_KEYWORDS.items():
        if any(k in low for k in kws):
            jp.role_family = fam
            break
    mode = "other"
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        head = s.rstrip(":").strip()
        is_head = len(head) < 45 and not head.startswith(("-", "*", "•")) and not head.endswith(".")
        if is_head:
            if _PREF_HEAD.match(head):
                mode = "pref"; continue
            if _REQ_HEAD.match(head):
                mode = "req"; continue
            if _RESP_HEAD.match(head):
                mode = "resp"; continue
            if _OTHER_HEAD.match(head):
                mode = "other"; continue
        skills = extract_skills(s)
        low_s = s.lower()
        inline_pref = bool(re.search(r"\b(plus|preferred|nice to have|bonus|good to have|is an advantage)\b", low_s))
        inline_req = bool(re.search(r"\b(must|required|essential|hands-on|proficien|strong|experience (?:with|in)|expertise)\b", low_s))
        for sk in skills:
            if mode == "req" and not inline_pref:
                jp.required[sk] = max(jp.required.get(sk, 0), 1.0 if inline_req or mode == "req" else 0.8)
            elif mode == "pref" or inline_pref:
                if sk not in jp.required:
                    jp.preferred[sk] = max(jp.preferred.get(sk, 0), 0.5)
            elif mode == "resp":
                jp.mentioned[sk] = max(jp.mentioned.get(sk, 0), 0.4)
            else:
                jp.mentioned[sk] = max(jp.mentioned.get(sk, 0), 0.3)
        if mode == "resp" and len(s) > 10:
            jp.responsibilities.append(s.lstrip("-*• "))
        ym = _YEARS.search(s)
        if ym and mode in ("req", "other") and "year" in low_s and jp.years_required == 0:
            jp.years_required = float(ym.group(1))
    # skills mentioned elsewhere but never classified get weight 0.3 (already) ; unstructured JD: treat all as required
    if not jp.required and not jp.preferred:
        for sk, w in jp.mentioned.items():
            jp.required[sk] = 0.8
        jp.mentioned = {}
    for sk in list(jp.mentioned):
        if sk in jp.required or sk in jp.preferred:
            jp.mentioned.pop(sk)
    return jp
