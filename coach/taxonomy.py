"""Skill taxonomy used to normalise skills across resumes, job descriptions and questions.

Each skill has a canonical name, a family, aliases and 'related' skills.  Related skills
let the job-fit scorer give *partial* credit (e.g. a candidate who knows PyTorch is a
partial match for a job that asks for TensorFlow).
"""
from __future__ import annotations
import re

# canonical: (family, [aliases], [related])
_RAW = {
    # programming languages
    "python": ("language", ["python3", "py"], ["pandas", "numpy"]),
    "java": ("language", ["core java", "java 8", "j2ee"], ["spring boot", "kotlin"]),
    "javascript": ("language", ["js", "es6", "ecmascript"], ["typescript", "node.js"]),
    "typescript": ("language", ["ts"], ["javascript"]),
    "c++": ("language", ["cpp", "c plus plus"], ["c"]),
    "c": ("language", [], ["c++"]),
    "c#": ("language", ["c sharp", "csharp"], [".net"]),
    "go": ("language", ["golang"], []),
    "kotlin": ("language", [], ["java"]),
    "r": ("language", ["r programming", "rstudio"], ["python"]),
    "scala": ("language", [], ["spark", "java"]),
    "bash": ("language", ["shell scripting", "shell", "bash scripting"], ["linux"]),
    "php": ("language", [], ["laravel"]),
    # data & analysis
    "sql": ("data", ["structured query language", "t-sql", "pl/sql"], ["mysql", "postgresql"]),
    "pandas": ("data", [], ["numpy", "python"]),
    "numpy": ("data", [], ["pandas", "scipy"]),
    "scipy": ("data", [], ["numpy"]),
    "excel": ("data", ["microsoft excel", "ms excel", "advanced excel", "pivot tables"], ["power bi"]),
    "power bi": ("data", ["powerbi", "power-bi"], ["tableau"]),
    "tableau": ("data", [], ["power bi"]),
    "data visualization": ("data", ["data visualisation", "dashboards", "dashboarding"], ["tableau", "power bi", "matplotlib"]),
    "matplotlib": ("data", [], ["seaborn", "plotly"]),
    "seaborn": ("data", [], ["matplotlib"]),
    "plotly": ("data", [], ["matplotlib"]),
    "statistics": ("data", ["statistical analysis", "hypothesis testing", "probability"], ["a/b testing"]),
    "a/b testing": ("data", ["ab testing", "experimentation"], ["statistics"]),
    "data cleaning": ("data", ["data wrangling", "data preprocessing", "data preparation", "data munging"], ["pandas"]),
    "eda": ("data", ["exploratory data analysis"], ["data visualization"]),
    "etl": ("data", ["data pipelines", "data pipeline", "elt"], ["airflow", "spark"]),
    "spark": ("data", ["apache spark", "pyspark"], ["hadoop", "scala"]),
    "hadoop": ("data", [], ["spark"]),
    "airflow": ("data", ["apache airflow"], ["etl"]),
    "kafka": ("data", ["apache kafka"], ["spark"]),
    "data warehousing": ("data", ["data warehouse", "snowflake", "redshift", "bigquery"], ["sql"]),
    # machine learning
    "machine learning": ("ml", ["ml", "supervised learning", "unsupervised learning"], ["scikit-learn", "deep learning"]),
    "scikit-learn": ("ml", ["sklearn", "scikit learn"], ["machine learning"]),
    "xgboost": ("ml", ["gradient boosting", "lightgbm", "catboost"], ["scikit-learn"]),
    "deep learning": ("ml", ["neural networks", "neural network", "dl"], ["pytorch", "tensorflow"]),
    "tensorflow": ("ml", ["tf", "keras"], ["pytorch", "deep learning"]),
    "pytorch": ("ml", ["torch"], ["tensorflow", "deep learning"]),
    "nlp": ("ml", ["natural language processing", "text mining", "text classification"], ["transformers", "machine learning"]),
    "transformers": ("ml", ["bert", "hugging face", "huggingface"], ["nlp", "deep learning"]),
    "computer vision": ("ml", ["cv", "image classification", "object detection", "opencv", "yolo"], ["deep learning"]),
    "llm": ("ml", ["large language models", "llms", "generative ai", "genai", "langchain"], ["nlp", "rag"]),
    "rag": ("ml", ["retrieval augmented generation", "retrieval-augmented generation"], ["llm", "vector database"]),
    "vector database": ("ml", ["faiss", "chroma", "pinecone", "vector search"], ["rag"]),
    "time series": ("ml", ["time series forecasting", "forecasting", "arima"], ["statistics"]),
    "feature engineering": ("ml", [], ["machine learning"]),
    "model deployment": ("ml", ["mlops", "model serving", "model deployment"], ["docker", "fastapi"]),
    "recommendation systems": ("ml", ["recommender systems", "recommender system", "collaborative filtering"], ["machine learning"]),
    # web
    "html": ("web", ["html5"], ["css"]),
    "css": ("web", ["css3", "sass", "scss"], ["html"]),
    "react": ("web", ["reactjs", "react.js"], ["javascript", "redux"]),
    "redux": ("web", [], ["react"]),
    "angular": ("web", ["angularjs"], ["typescript"]),
    "vue": ("web", ["vue.js", "vuejs"], ["javascript"]),
    "node.js": ("web", ["nodejs", "node", "express", "express.js"], ["javascript"]),
    "django": ("web", [], ["flask", "python"]),
    "flask": ("web", [], ["django", "fastapi"]),
    "fastapi": ("web", [], ["flask"]),
    "spring boot": ("web", ["spring", "spring framework"], ["java"]),
    "laravel": ("web", [], ["php"]),
    ".net": ("web", ["asp.net", "dotnet", ".net core"], ["c#"]),
    "rest api": ("web", ["rest apis", "restful", "restful apis", "rest", "api development"], ["graphql"]),
    "graphql": ("web", [], ["rest api"]),
    "microservices": ("web", ["microservice architecture"], ["rest api", "docker"]),
    "streamlit": ("web", [], ["flask"]),
    # databases
    "mysql": ("database", [], ["sql", "postgresql"]),
    "postgresql": ("database", ["postgres"], ["sql", "mysql"]),
    "mongodb": ("database", ["mongo", "nosql"], ["redis"]),
    "redis": ("database", [], ["mongodb"]),
    "sqlite": ("database", [], ["sql"]),
    "elasticsearch": ("database", [], ["mongodb"]),
    # devops/cloud
    "docker": ("devops", ["containers", "containerization"], ["kubernetes"]),
    "kubernetes": ("devops", ["k8s"], ["docker"]),
    "aws": ("cloud", ["amazon web services", "ec2", "s3", "lambda"], ["azure", "gcp"]),
    "azure": ("cloud", ["microsoft azure"], ["aws", "gcp"]),
    "gcp": ("cloud", ["google cloud", "google cloud platform"], ["aws", "azure"]),
    "ci/cd": ("devops", ["cicd", "continuous integration", "continuous delivery", "continuous deployment"], ["jenkins", "github actions"]),
    "jenkins": ("devops", [], ["ci/cd", "github actions"]),
    "github actions": ("devops", [], ["jenkins", "ci/cd"]),
    "terraform": ("devops", ["infrastructure as code", "iac"], ["ansible"]),
    "ansible": ("devops", [], ["terraform"]),
    "linux": ("devops", ["unix"], ["bash"]),
    "git": ("tools", ["github", "gitlab", "version control"], []),
    "monitoring": ("devops", ["prometheus", "grafana", "observability"], ["linux"]),
    "networking": ("devops", ["tcp/ip", "dns"], ["linux"]),
    # cs fundamentals / engineering
    "data structures": ("cs", ["dsa", "algorithms", "data structures and algorithms"], []),
    "oop": ("cs", ["object oriented programming", "object-oriented programming", "object oriented design"], ["java"]),
    "system design": ("cs", ["distributed systems", "scalability"], ["microservices"]),
    "testing": ("cs", ["unit testing", "pytest", "junit", "test automation", "selenium"], []),
    "agile": ("process", ["scrum", "kanban", "sprint planning"], []),
    "jira": ("process", [], ["agile"]),
    # business / soft
    "business analysis": ("business", ["requirements gathering", "stakeholder management", "business requirements"], ["agile"]),
    "communication": ("soft", ["communication skills", "presentation skills", "public speaking"], []),
    "leadership": ("soft", ["team leadership", "mentoring", "team lead"], []),
    "problem solving": ("soft", ["problem-solving", "analytical thinking", "critical thinking"], []),
    "teamwork": ("soft", ["collaboration", "team player", "cross-functional"], []),
}

SKILLS: dict[str, dict] = {
    k: {"family": v[0], "aliases": v[1], "related": v[2]} for k, v in _RAW.items()
}

# alias -> canonical
ALIAS_TO_SKILL: dict[str, str] = {}
for _name, _info in SKILLS.items():
    ALIAS_TO_SKILL[_name] = _name
    for _a in _info["aliases"]:
        ALIAS_TO_SKILL[_a.lower()] = _name

TECHNICAL_FAMILIES = {"language", "data", "ml", "web", "database", "devops", "cloud", "cs", "tools"}


def _build_pattern(alias: str) -> re.Pattern:
    esc = re.escape(alias)
    # custom word boundaries so c++, c#, .net, node.js, ci/cd work
    return re.compile(rf"(?<![A-Za-z0-9+#]){esc}(?![A-Za-z0-9+#])", re.IGNORECASE)


# Short/ambiguous aliases are only accepted in specific forms to avoid false positives.
_AMBIGUOUS = {"r", "c", "go", "ts", "js", "tf", "cv", "dl", "ml", "py", "node", "rest", "shell", "spring", "mongo", "excel"}

_PATTERNS: list[tuple[re.Pattern, str, str]] = []
for _alias, _canon in sorted(ALIAS_TO_SKILL.items(), key=lambda kv: -len(kv[0])):
    _PATTERNS.append((_build_pattern(_alias), _canon, _alias))


def extract_skills(text: str) -> dict[str, int]:
    """Return {canonical_skill: mention_count} found in free text."""
    found: dict[str, int] = {}
    if not text:
        return found
    for pat, canon, alias in _PATTERNS:
        if alias in _AMBIGUOUS:
            # single-letter / ambiguous aliases need a programming context
            if alias in {"r", "c", "go"}:
                ctx = re.compile(
                    rf"(?:\b(?:in|using|with|and|,|/)\s*{re.escape(alias)}\b(?:\s*(?:programming|language|,|/|and)|\s*$)|"
                    rf"{re.escape(alias)}\s+(?:programming|language)|"
                    rf"(?:languages?|skills?|stack|proficient|programming)[^.\n]{{0,60}}[\s,:/]{re.escape(alias)}[\s,./;)]|"
                    rf"(?:languages?|skills?|stack)[^.\n]{{0,15}}:\s*[^.\n]*[\s,/]{re.escape(alias)}(?:[\s,./;)]|$))",
                    re.IGNORECASE,
                )
                n = len(ctx.findall(text))
            else:
                n = len(pat.findall(text))
        else:
            n = len(pat.findall(text))
        if n:
            found[canon] = found.get(canon, 0) + n
    return found


def skill_family(skill: str) -> str:
    return SKILLS.get(skill, {}).get("family", "other")


def related_skills(skill: str) -> list[str]:
    return SKILLS.get(skill, {}).get("related", [])


def are_related(a: str, b: str) -> bool:
    return b in related_skills(a) or a in related_skills(b)


def is_technical(skill: str) -> bool:
    return skill_family(skill) in TECHNICAL_FAMILIES


# ------------------------------------------------------------------ extension point for external taxonomies (O*NET / ESCO)
def register_skill(name: str, aliases: list[str] | None = None, family: str = "external", related: list[str] | None = None) -> str:
    """Add aliases to an existing skill, or add a new skill.  Rebuilds the matching patterns.  Returns the canonical name."""
    name = name.strip().lower()
    info = SKILLS.setdefault(name, {"family": family, "aliases": [], "related": related or []})
    for a in [name] + [x.strip().lower() for x in (aliases or [])]:
        if a and a not in ALIAS_TO_SKILL:
            ALIAS_TO_SKILL[a] = name
            if a != name:
                info["aliases"].append(a)
            _PATTERNS.append((_build_pattern(a), name, a))
    _PATTERNS.sort(key=lambda t: -len(t[2]))
    return name


# ------------------------------------------------------------------ display categories used by the Resume Analysis page
DISPLAY_CATEGORIES = ["Programming", "Data Science", "Machine Learning", "Deep Learning", "NLP / Generative AI", "Databases", "Cloud", "BI / Visualization", "Other"]
_CATEGORY_OVERRIDES = {
    "deep learning": "Deep Learning", "tensorflow": "Deep Learning", "pytorch": "Deep Learning", "computer vision": "Deep Learning",
    "nlp": "NLP / Generative AI", "transformers": "NLP / Generative AI", "llm": "NLP / Generative AI", "rag": "NLP / Generative AI", "vector database": "NLP / Generative AI",
    "power bi": "BI / Visualization", "tableau": "BI / Visualization", "data visualization": "BI / Visualization", "matplotlib": "BI / Visualization",
    "seaborn": "BI / Visualization", "plotly": "BI / Visualization", "excel": "BI / Visualization", "streamlit": "BI / Visualization",
    "sql": "Databases", "data warehousing": "Databases",
    "machine learning": "Machine Learning", "scikit-learn": "Machine Learning", "xgboost": "Machine Learning", "time series": "Machine Learning",
    "feature engineering": "Machine Learning", "model deployment": "Machine Learning", "recommendation systems": "Machine Learning",
}


def display_category(skill: str) -> str:
    """Category shown on the Resume Analysis page (a presentation grouping of the taxonomy families)."""
    if skill in _CATEGORY_OVERRIDES:
        return _CATEGORY_OVERRIDES[skill]
    fam = skill_family(skill)
    return {"language": "Programming", "data": "Data Science", "database": "Databases", "cloud": "Cloud"}.get(fam, "Other")
