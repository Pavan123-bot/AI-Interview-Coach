"""Resume parsing -> structured candidate profile with evidence units."""
from __future__ import annotations
import re
from dataclasses import dataclass, field, asdict
from .text_utils import normalize, split_sentences
from .taxonomy import extract_skills

SECTION_ALIASES = {
    "summary": ["summary", "profile", "objective", "about me", "career objective", "professional summary"],
    "skills": ["skills", "technical skills", "key skills", "core competencies", "skills & tools", "tech stack"],
    "experience": ["experience", "work experience", "professional experience", "employment", "internships", "internship", "work history"],
    "projects": ["projects", "academic projects", "personal projects", "key projects", "project work"],
    "education": ["education", "academics", "academic background", "qualifications"],
    "certifications": ["certifications", "certificates", "courses", "achievements", "awards"],
}
_HEAD_LOOKUP = {a: sec for sec, al in SECTION_ALIASES.items() for a in al}

_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|k\b|x\b|\+)?")
_YEARS = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.I)
_RANGE = re.compile(r"\b((?:19|20)\d{2})\s*[-–to]+\s*((?:19|20)\d{2}|present|current)\b", re.I)


@dataclass
class Evidence:
    eid: int
    text: str
    section: str
    skills: list = field(default_factory=list)
    heading: str = ""            # project / company the line belongs to
    numbers: list = field(default_factory=list)
    page: int = 1                # 1-based page of the source document (PDF); 1 for single-page / text inputs


@dataclass
class CandidateProfile:
    raw_text: str
    name: str = "Candidate"
    sections: dict = field(default_factory=dict)
    skills: dict = field(default_factory=dict)           # skill -> mention count (whole resume)
    skill_sections: dict = field(default_factory=dict)   # skill -> set(sections)
    projects: list = field(default_factory=list)         # [{"name":..., "text":..., "skills":[...]}]
    experience: list = field(default_factory=list)       # [{"title":..., "bullets":[...]}]
    education: list = field(default_factory=list)
    certifications: list = field(default_factory=list)
    years_experience: float = 0.0
    evidence: list = field(default_factory=list)         # list[Evidence]
    numbers: set = field(default_factory=set)
    orgs: set = field(default_factory=set)

    def to_dict(self):
        d = asdict(self)
        d.pop("raw_text", None)
        d["skill_sections"] = {k: sorted(v) for k, v in self.skill_sections.items()}
        d["numbers"] = sorted(self.numbers)
        d["orgs"] = sorted(self.orgs)
        return d


def _heading_of(line: str):
    l = re.sub(r"[:\-–|_*#]+$", "", line.strip().lower()).strip()
    l = re.sub(r"^[#*\s]+", "", l)
    if len(l) <= 40 and l in _HEAD_LOOKUP:
        return _HEAD_LOOKUP[l]
    return None


def split_sections(text: str) -> dict:
    sections = {"header": []}
    cur = "header"
    for ln in text.split("\n"):
        sec = _heading_of(ln) if ln.strip() else None
        if sec:
            cur = sec
            sections.setdefault(cur, [])
            continue
        sections.setdefault(cur, []).append(ln)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}


def _estimate_years(text: str, exp_text: str) -> float:
    explicit = [float(m.group(1)) for m in _YEARS.finditer(text[:600])]
    if explicit:
        return max(explicit)
    total = 0.0
    for a, b in _RANGE.findall(exp_text or ""):
        b = 2025 if b.lower() in ("present", "current") else int(b)
        total += max(0, min(b - int(a), 15))
    return round(total, 1)


def _group_blocks(sec_text: str):
    """Group lines into (heading, [bullets]) blocks: a non-bullet line followed by bullets is a heading."""
    blocks, cur = [], None
    for ln in sec_text.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        is_bullet = ln.startswith(("-", "*", "•"))
        if not is_bullet and (cur is None or cur["bullets"] or len(ln) < 90):
            if cur is None or cur["bullets"]:
                cur = {"heading": ln, "bullets": []}
                blocks.append(cur)
            else:  # consecutive heading lines
                cur["heading"] += " " + ln
        else:
            if cur is None:
                cur = {"heading": "", "bullets": []}
                blocks.append(cur)
            cur["bullets"].append(ln.lstrip("-*• ").strip())
    return blocks


def parse_resume(text: str, pages: list[str] | None = None) -> CandidateProfile:
    """pages: optional per-page texts (from read_pages) used only to record the page of each evidence unit."""
    text = normalize(text)
    norm_pages = [normalize(p).lower() for p in pages] if pages else []
    prof = CandidateProfile(raw_text=text)
    prof.sections = split_sections(text)
    first = text.split("\n")[0].strip()
    prof.name = first if 2 <= len(first) <= 40 and "@" not in first and not _heading_of(first) else "Candidate"

    prof.skills = extract_skills(text)
    for sec, body in prof.sections.items():
        for s in extract_skills(body):
            prof.skill_sections.setdefault(s, set()).add(sec)
    prof.years_experience = _estimate_years(text, prof.sections.get("experience", ""))

    eid = 0
    def add_ev(t, section, heading=""):
        nonlocal eid
        t = t.strip()
        if len(t) < 4:
            return
        sk = list(extract_skills(t))
        nums = [n.strip() for n in _NUM.findall(t)]
        pg = next((i + 1 for i, pt in enumerate(norm_pages) if t.lower()[:60] in pt), 1) if norm_pages else 1
        prof.evidence.append(Evidence(eid, t, section, sk, heading, nums, page=pg))
        prof.numbers.update(n.strip().lower().replace(",", "") for n in nums)
        eid += 1

    for sec in ("experience", "projects"):
        body = prof.sections.get(sec, "")
        for blk in _group_blocks(body):
            head = blk["heading"]
            bullets = blk["bullets"]
            if sec == "projects":
                psk = set()
                for b in bullets:
                    psk.update(extract_skills(b))
                prof.projects.append({"name": head, "text": " ".join(bullets), "skills": sorted(psk), "bullets": bullets})
            else:
                prof.experience.append({"title": head, "bullets": bullets})
                m = re.search(r"-\s*([A-Z][\w&. ]+?)\s*(?:\(|,|$)", head)
                if m:
                    prof.orgs.add(m.group(1).strip().lower())
            if head:
                add_ev(head, sec, head)
            for b in bullets:
                add_ev(b, sec, head)
    for sec in ("summary", "skills", "education", "certifications"):
        for s in split_sentences(prof.sections.get(sec, "")):
            add_ev(s, sec)
    if not prof.evidence:                         # unstructured resume fallback
        for s in split_sentences(text):
            add_ev(s, "other")
    prof.education = [s for s in split_sentences(prof.sections.get("education", ""))]
    prof.certifications = [s for s in split_sentences(prof.sections.get("certifications", ""))]
    for p in prof.projects:
        prof.orgs.add(p["name"].lower())
    return prof
