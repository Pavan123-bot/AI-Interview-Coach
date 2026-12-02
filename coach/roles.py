"""Target roles -> the skills/topics that matter for each (weights 0-1).  Used by question selection and mastery.
Questions themselves are NOT role-specific; the role only changes which questions are prioritised."""
from __future__ import annotations

ROLE_SKILLS: dict[str, dict[str, float]] = {
    "Data Scientist": {"python": 1, "statistics": 1, "machine learning": 1, "sql": .8, "data science": 1, "a/b testing": .7, "pandas": .7, "scikit-learn": .6,
                       "feature engineering": .7, "data visualization": .5, "time series": .4, "data cleaning": .6},
    "ML Engineer": {"python": 1, "machine learning": 1, "deep learning": .8, "model deployment": 1, "docker": .6, "ci/cd": .5, "feature engineering": .7,
                    "scikit-learn": .6, "tensorflow": .5, "system design": .6, "testing": .4, "kubernetes": .3, "aws": .4},
    "AI Engineer": {"python": 1, "llm": 1, "rag": 1, "nlp": .8, "deep learning": .8, "model deployment": .7, "system design": .6, "machine learning": .7, "docker": .4},
    "Data Analyst": {"sql": 1, "excel": .8, "data visualization": 1, "statistics": .8, "tableau": .6, "power bi": .6, "python": .6, "pandas": .6,
                     "data cleaning": .8, "data science": .5, "a/b testing": .4, "etl": .4},
    "NLP Engineer": {"nlp": 1, "python": 1, "deep learning": .8, "llm": .8, "rag": .6, "machine learning": .7, "transformers": .7, "model deployment": .4},
    "Software Engineer": {"python": .8, "data structures": 1, "system design": 1, "oop": .8, "sql": .6, "git": .6, "testing": .7, "rest api": .6,
                          "docker": .4, "java": .5, "javascript": .4, "microservices": .4, "problem solving": .8},
}
# a soft topic every role shares
GENERAL = {"communication": .5, "problem solving": .5, "teamwork": .4}


def role_weight(role: str | None, skill: str) -> float:
    if not role:
        return 0.0
    return ROLE_SKILLS.get(role, {}).get(skill, GENERAL.get(skill, 0.0))


def target_role_for_job(title: str, role_family: str = "") -> str:
    """Best-matching interview target role for a job title (keyword heuristic over the roles this tool supports)."""
    t = f"{title} {role_family}".lower()
    for needle, role in (("nlp", "NLP Engineer"), ("natural language", "NLP Engineer"), ("machine learning", "ML Engineer"), ("ml engineer", "ML Engineer"),
                         ("ai engineer", "AI Engineer"), ("artificial intelligence", "AI Engineer"), ("llm", "AI Engineer"), ("data scien", "Data Scientist"),
                         ("analyst", "Data Analyst"), ("analytics", "Data Analyst")):
        if needle in t:
            return role
    return "Software Engineer"
