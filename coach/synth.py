"""Synthetic data generators.

Used ONLY because the public Kaggle datasets could not be downloaded in the build
environment.  Every generated file is labelled `source=synthetic`.  `data_loader.py`
automatically prefers real CSVs dropped in `data/external/` when present.
"""
from __future__ import annotations
import random
import pandas as pd
from .question_bank_data import TECH, HR, BEHAVIORAL, PROJECT, SCENARIO

ROLES = {
    "Data Scientist": dict(
        core=["python", "machine learning", "statistics", "sql", "pandas", "scikit-learn", "data visualization", "feature engineering"],
        extra=["deep learning", "nlp", "xgboost", "tensorflow", "pytorch", "time series", "a/b testing", "spark", "eda", "numpy", "matplotlib"],
        related_roles=["Machine Learning Engineer", "Data Analyst"], title="Data Scientist"),
    "Machine Learning Engineer": dict(
        core=["python", "machine learning", "deep learning", "pytorch", "docker", "model deployment", "scikit-learn", "git"],
        extra=["tensorflow", "kubernetes", "aws", "fastapi", "nlp", "computer vision", "airflow", "ci/cd", "llm", "rag", "transformers", "vector database"],
        related_roles=["Data Scientist", "DevOps Engineer"], title="Machine Learning Engineer"),
    "Data Analyst": dict(
        core=["sql", "excel", "power bi", "tableau", "data visualization", "statistics", "data cleaning", "python"],
        extra=["pandas", "eda", "a/b testing", "etl", "business analysis", "communication", "matplotlib", "seaborn"],
        related_roles=["Data Scientist", "Business Analyst"], title="Data Analyst"),
    "Backend Developer": dict(
        core=["java", "spring boot", "rest api", "sql", "mysql", "git", "microservices", "oop"],
        extra=["docker", "mongodb", "redis", "kafka", "aws", "ci/cd", "postgresql", "testing", "system design", "python", "django", "node.js"],
        related_roles=["Full Stack Developer", "DevOps Engineer"], title="Backend Developer"),
    "Frontend Developer": dict(
        core=["javascript", "react", "html", "css", "typescript", "git", "rest api", "testing"],
        extra=["redux", "angular", "vue", "graphql", "node.js", "agile", "communication", "ci/cd"],
        related_roles=["Full Stack Developer"], title="Frontend Developer"),
    "Full Stack Developer": dict(
        core=["javascript", "react", "node.js", "mongodb", "rest api", "html", "css", "git"],
        extra=["typescript", "sql", "docker", "aws", "django", "python", "postgresql", "redis", "ci/cd", "testing", "graphql"],
        related_roles=["Frontend Developer", "Backend Developer"], title="Full Stack Developer"),
    "DevOps Engineer": dict(
        core=["docker", "kubernetes", "ci/cd", "linux", "aws", "terraform", "git", "bash"],
        extra=["jenkins", "ansible", "monitoring", "python", "azure", "github actions", "networking", "gcp"],
        related_roles=["Backend Developer", "Machine Learning Engineer"], title="DevOps Engineer"),
    "Business Analyst": dict(
        core=["business analysis", "sql", "excel", "power bi", "communication", "agile", "jira", "data visualization"],
        extra=["tableau", "statistics", "stakeholder management" if False else "problem solving", "leadership", "teamwork", "python"],
        related_roles=["Data Analyst"], title="Business Analyst"),
}

DISPLAY = {  # nicer display names in text
    "python": "Python", "sql": "SQL", "machine learning": "machine learning", "deep learning": "deep learning",
    "nlp": "NLP", "pandas": "Pandas", "numpy": "NumPy", "scikit-learn": "scikit-learn", "xgboost": "XGBoost",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch", "statistics": "statistics", "excel": "Excel",
    "power bi": "Power BI", "tableau": "Tableau", "data visualization": "data visualization",
    "java": "Java", "spring boot": "Spring Boot", "rest api": "REST APIs", "mysql": "MySQL", "postgresql": "PostgreSQL",
    "mongodb": "MongoDB", "redis": "Redis", "docker": "Docker", "kubernetes": "Kubernetes", "aws": "AWS", "azure": "Azure",
    "gcp": "GCP", "ci/cd": "CI/CD", "git": "Git", "javascript": "JavaScript", "typescript": "TypeScript", "react": "React",
    "node.js": "Node.js", "html": "HTML", "css": "CSS", "redux": "Redux", "angular": "Angular", "vue": "Vue",
    "graphql": "GraphQL", "django": "Django", "linux": "Linux", "terraform": "Terraform", "ansible": "Ansible",
    "jenkins": "Jenkins", "bash": "Bash", "kafka": "Kafka", "spark": "Spark", "airflow": "Airflow", "etl": "ETL",
    "llm": "LLMs", "rag": "RAG", "fastapi": "FastAPI", "flask": "Flask", "microservices": "microservices",
    "oop": "object-oriented programming", "testing": "testing", "system design": "system design",
    "monitoring": "monitoring", "networking": "networking", "github actions": "GitHub Actions",
    "business analysis": "business analysis", "communication": "communication", "agile": "Agile", "jira": "Jira",
    "a/b testing": "A/B testing", "time series": "time series forecasting", "eda": "exploratory data analysis",
    "feature engineering": "feature engineering", "model deployment": "model deployment", "computer vision": "computer vision",
    "transformers": "Transformers", "vector database": "FAISS", "data cleaning": "data cleaning", "matplotlib": "Matplotlib",
    "seaborn": "Seaborn", "problem solving": "problem solving", "leadership": "leadership", "teamwork": "teamwork",
}


DISPLAY.update({"streamlit": "Streamlit", "flask": "Flask", "hadoop": "Hadoop", "scipy": "SciPy", "elasticsearch": "Elasticsearch", "sqlite": "SQLite",
                "vue": "Vue", "c++": "C++", "c#": "C#", ".net": ".NET", "go": "Go", "r": "R", "php": "PHP", "scala": "Scala", "kotlin": "Kotlin",
                "excel": "Excel", "tensorflow": "TensorFlow", "plotly": "Plotly", "laravel": "Laravel", "tableau": "Tableau"})


def disp(s: str) -> str:
    return DISPLAY.get(s, s)

# ------------------------------------------------------------------ question bank
def build_question_bank() -> pd.DataFrame:
    rows = []
    for skill, diff, q, kp in TECH:
        rows.append(dict(type="technical", skill=skill, difficulty=diff, question=q, key_points=kp))
    for diff, q, kp in HR:
        rows.append(dict(type="hr", skill="communication", difficulty=diff, question=q, key_points=kp))
    for diff, q, kp in BEHAVIORAL:
        rows.append(dict(type="behavioral", skill="teamwork", difficulty=diff, question=q, key_points=kp))
    for diff, q, kp in PROJECT:
        rows.append(dict(type="project", skill="problem solving", difficulty=diff, question=q, key_points=kp))
    for skill, diff, q, kp in SCENARIO:
        rows.append(dict(type="scenario", skill=skill, difficulty=diff, question=q, key_points=kp))
    df = pd.DataFrame(rows)
    df.insert(0, "qid", [f"Q{i:03d}" for i in range(1, len(df) + 1)])
    df["source"] = "handwritten"
    return df

# ------------------------------------------------------------------ augmented training questions
_TECH_T = [
    "What are the key concepts you should know about {s}?", "How would you debug a performance problem involving {s}?",
    "What are common pitfalls when working with {s}?", "Explain best practices for using {s} in production.",
    "When would you avoid using {s}?", "How do you test code or systems that rely on {s}?",
    "Compare {s} with {t} and explain the trade-offs.", "Explain how {s} works internally.",
    "What are the advantages and limitations of {s}?", "Can you describe the architecture behind {s}?",
    "How would you optimise a solution built with {s}?", "What security considerations apply when using {s}?",
    "Write down the steps to set up and configure {s} for a new team.", "What is the difference between basic and advanced usage of {s}?",
]
_HR_T = [
    "Describe your {a}.", "How would you explain your {a} to us?", "What is your view on {a}?",
    "Tell us about your {a} and how it fits this company.", "How important is {a} to you?",
]
_HR_A = ["career goals", "strengths and weaknesses", "salary expectations", "reasons for changing jobs", "work-life balance",
         "ideal work culture", "long-term plans", "learning attitude", "notice period and availability", "expectation from your manager",
         "motivation for applying", "personality at work", "interest in this industry", "preferred team size", "attitude to feedback"]
_HR_T2 = [
    ("How do you handle {x}?", ["pressure at work", "tight deadlines", "unclear requirements", "criticism from a manager", "a heavy workload", "workplace stress", "sudden changes in plans"]),
    ("What do you know about our {y}?", ["company", "products", "industry", "competitors", "mission and values"]),
    ("Do you have any {z} for us?", ["questions", "doubts", "concerns about the role"]),
    ("Are you comfortable with {w}?", ["relocation", "night shifts", "frequent travel", "working on weekends", "remote work"]),
    ("What kind of {l} do you want to become?", ["leader", "team member", "professional", "mentor"]),
    ("How do you prioritise {x}?", ["competing tasks", "your daily work", "requests from different people", "learning goals"]),
    ("How would you decide between {a}?", ["two job offers", "a higher salary and a better role", "a startup and a large company"]),
    ("What would you do in {t}?", ["your first month here", "your first 90 days", "your first week"]),
]
_TECH_T2 = [
    ("How do you handle {x} in {s}?", ["missing values", "memory problems", "concurrency", "errors and exceptions", "large inputs", "schema changes", "version upgrades"]),
    ("How do you choose the right {x} for a {s} problem?", ["algorithm", "data structure", "library", "design pattern", "chart", "model"]),
    ("How would you decide which {x} to use with {s}?", ["framework", "index", "configuration", "tool"]),
]
_BEH_T = [
    "Tell me about a time when you {x}.", "Describe a situation where you {x}.", "Give me an example of when you {x}.",
    "Can you share an experience where you {x}?", "Think of an occasion when you {x}. What happened?",
]
_BEH_X = ["missed a deadline", "resolved a disagreement in your team", "handled a demanding client", "took the lead on a task",
          "had to say no to a request", "made an unpopular decision", "helped a colleague who was falling behind",
          "recovered from a mistake at work", "worked under heavy pressure", "adapted to a sudden change in plans",
          "convinced a sceptical stakeholder", "managed conflicting priorities", "received harsh feedback",
          "went beyond your job description", "worked with a difficult person", "learned something completely new in a short time",
          "had to make a quick decision", "mentored a junior", "improved how your team worked", "disagreed with a senior colleague"]
_PRJ_T = [
    "Explain the {a} of your {p} project.", "Walk me through the {a} in the {p} you built.", "What was the {a} in your {p} project?",
    "How did you handle the {a} while building your {p}?", "Describe the {a} you chose for your {p}.",
]
_PRJ_A = ["architecture", "data pipeline", "evaluation metrics", "biggest challenge", "your own contribution", "technology stack",
          "testing approach", "deployment process", "results", "limitations", "team structure", "design decisions", "dataset used",
          "scalability plan", "user feedback"]
_PRJ_P = ["final year", "capstone", "internship", "machine learning", "web application", "data analysis", "college", "personal", "team", "open-source"]


_SCN_SIT = ["your model's accuracy suddenly drops in production", "a dashboard shows numbers that do not match the database", "your training data has many missing values",
            "a stakeholder asks for a result by tomorrow but the data is messy", "your API becomes slow after a traffic spike", "a classifier is biased against one group",
            "your query takes minutes on a growing table", "your chatbot gives answers that are not in the documents", "two teammates disagree on the approach",
            "a key feature turns out to leak the target", "the client changes the requirements halfway through", "your pipeline fails every night at the same step",
            "an experiment shows a small uplift that is not significant", "your neural network stops improving after a few epochs", "a deployed model must run on limited hardware",
            "a colleague claims a correlation proves causation", "the labels in your dataset look unreliable", "a report has duplicate and inconsistent records",
            "you discover a serious bug a day before the deadline", "a new data source has a different format"]
_SCN_T = ["Imagine {x}. What would you do?", "Suppose {x}. How would you handle it?", "Scenario: {x}. Walk me through your next steps.",
          "Your team notices that {x}. How do you respond?", "Consider a case where {x}. What is your approach?", "What would you do if {x}?",
          "Say {x}. How would you investigate and fix it?"]


def build_training_questions(n_per_type: int = 320, seed: int = 42) -> pd.DataFrame:
    rnd = random.Random(seed)
    skills = [t[0] for t in TECH]
    rows = []
    for _ in range(n_per_type):
        s, t = rnd.sample(skills, 2)
        rows.append(("technical", rnd.choice(_TECH_T).format(s=disp(s), t=disp(t))))
        rows.append(("hr", rnd.choice(_HR_T).format(a=rnd.choice(_HR_A))))
        t2, opts = rnd.choice(_HR_T2)
        rows.append(("hr", t2.format(x=rnd.choice(opts), y=rnd.choice(opts), z=rnd.choice(opts), w=rnd.choice(opts), l=rnd.choice(opts), a=rnd.choice(opts), t=rnd.choice(opts))))
        t3, o3 = rnd.choice(_TECH_T2)
        rows.append(("technical", t3.format(x=rnd.choice(o3), s=disp(rnd.choice(skills)))))
        rows.append(("behavioral", rnd.choice(_BEH_T).format(x=rnd.choice(_BEH_X))))
        rows.append(("project", rnd.choice(_PRJ_T).format(a=rnd.choice(_PRJ_A), p=rnd.choice(_PRJ_P))))
        rows.append(("scenario", rnd.choice(_SCN_T).format(x=rnd.choice(_SCN_SIT))))
    df = pd.DataFrame(rows, columns=["type", "question"]).drop_duplicates().reset_index(drop=True)
    df["source"] = "synthetic_template"
    return df

# ------------------------------------------------------------------ job descriptions
_RESP = {
    "Data Scientist": ["Build and evaluate predictive models on large datasets", "Translate business questions into analytical problems", "Communicate insights to non-technical stakeholders", "Design experiments and measure impact"],
    "Machine Learning Engineer": ["Take models from research to production", "Build scalable training and inference pipelines", "Monitor model performance and drift", "Collaborate with data scientists and platform teams"],
    "Data Analyst": ["Build dashboards and recurring reports", "Query and clean data from multiple sources", "Identify trends and present recommendations", "Work with business teams to define metrics"],
    "Backend Developer": ["Design and build scalable backend services and APIs", "Write clean, tested and maintainable code", "Optimise database queries and system performance", "Participate in code reviews and design discussions"],
    "Frontend Developer": ["Build responsive, accessible user interfaces", "Collaborate with designers and backend engineers", "Optimise web performance", "Write unit and integration tests for UI components"],
    "Full Stack Developer": ["Develop end-to-end features across the frontend and backend", "Design REST APIs and database schemas", "Deploy and maintain web applications", "Collaborate in an agile team"],
    "DevOps Engineer": ["Build and maintain CI/CD pipelines", "Manage cloud infrastructure using code", "Improve reliability, monitoring and incident response", "Automate repetitive operational tasks"],
    "Business Analyst": ["Gather and document business requirements", "Analyse process data and recommend improvements", "Work with stakeholders and technical teams", "Prepare dashboards and presentations"],
}


def build_job_descriptions(n_per_role: int = 14, seed: int = 42) -> pd.DataFrame:
    rnd = random.Random(seed + 1)
    rows = []
    cos = ["Nimbus Analytics", "BrightPath Tech", "Orion Systems", "Kestrel Labs", "Zenith Retail", "Pioneer Health", "Atlas Fintech",
           "Verdant Energy", "Lumen Software", "Helix Logistics", "Quanta Works", "Meridian Cloud"]
    for role, info in ROLES.items():
        for i in range(n_per_role):
            req = list(dict.fromkeys(rnd.sample(info["core"], k=min(len(info["core"]), rnd.randint(5, 7)))))
            pool = [s for s in info["extra"] if s not in req]
            pref = rnd.sample(pool, k=min(len(pool), rnd.randint(2, 4)))
            yrs = rnd.choice([0, 1, 2, 3, 4, 5])
            level = "Junior " if yrs <= 1 else ("Senior " if yrs >= 5 else "")
            resp = rnd.sample(_RESP[role], 3)
            text = (
                f"{rnd.choice(cos)} is hiring a {level}{info['title']}.\n\n"
                f"About the role\nYou will join a growing team and {resp[0].lower()}. "
                f"We value ownership and clear communication.\n\n"
                f"Responsibilities\n" + "\n".join(f"- {r}" for r in resp) + "\n\n"
                f"Requirements\n- {yrs}+ years of relevant experience" + (" (freshers with strong projects may apply)" if yrs <= 1 else "") + "\n"
                + "\n".join(f"- Hands-on experience with {disp(s)}" for s in req)
                + "\n\nPreferred qualifications\n" + "\n".join(f"- Knowledge of {disp(s)} is a plus" for s in pref)
                + "\n\nEducation\n- Bachelor's degree in Computer Science, Engineering, Statistics or a related field\n"
            )
            rows.append(dict(jd_id=f"JD{len(rows)+1:03d}", role=role, years_required=yrs,
                             required_skills="|".join(req), preferred_skills="|".join(pref), text=text, source="synthetic"))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ resumes
_FIRST = ["Aarav", "Ananya", "Rohan", "Priya", "Karthik", "Sneha", "Vikram", "Meera", "Arjun", "Divya", "Rahul", "Neha", "Siddharth",
          "Isha", "Aditya", "Pooja", "Manish", "Kavya", "Nikhil", "Riya"]
_LAST = ["Sharma", "Reddy", "Iyer", "Patel", "Nair", "Gupta", "Mehta", "Rao", "Kulkarni", "Singh", "Das", "Joshi"]
_COLLEGES = ["National Institute of Technology", "State Engineering College", "City Institute of Technology", "University College of Engineering",
             "Institute of Science and Technology"]
_DEGREES = ["B.Tech in Computer Science", "B.E. in Information Technology", "B.Sc in Computer Science", "M.Sc in Data Science", "B.Tech in Electronics", "MCA"]
_COMP = ["Acme Software", "DataNest", "CloudBridge", "InfoCore", "Skyline Technologies", "NovaSoft", "PixelWorks", "ByteForge"]
_PROJ_NAMES = {
    "Data Scientist": ["Customer churn prediction", "Sales forecasting model", "Credit risk scoring", "Sentiment analysis of product reviews"],
    "Machine Learning Engineer": ["Real-time image classification service", "Fraud detection pipeline", "Recommendation engine", "Document classification API"],
    "Data Analyst": ["Retail sales dashboard", "HR attrition analysis", "Marketing campaign performance report", "Supply chain KPI dashboard"],
    "Backend Developer": ["Online banking microservices", "Inventory management API", "Order processing system", "Library management backend"],
    "Frontend Developer": ["E-commerce storefront UI", "Portfolio builder", "Weather dashboard", "Task management web app"],
    "Full Stack Developer": ["Food delivery web app", "Job portal platform", "Expense tracker", "Real-time chat application"],
    "DevOps Engineer": ["CI/CD pipeline for microservices", "Infrastructure automation with Terraform", "Kubernetes cluster monitoring", "Zero-downtime deployment setup"],
    "Business Analyst": ["Process improvement analysis", "Customer onboarding requirements study", "Operations KPI reporting", "Sales pipeline dashboard"],
}
_METRICS = [("reduced processing time by {n}%", (15, 60)), ("improved accuracy to {n}%", (82, 96)), ("served {n} daily users", (200, 5000)),
            ("cut manual effort by {n}%", (20, 70)), ("increased conversion by {n}%", (5, 25)), ("handled {n}k records per day", (10, 500))]


def _metric(rnd):
    t, (a, b) = rnd.choice(_METRICS)
    return t.format(n=rnd.randint(a, b))


def _bullet(rnd, skills):
    s = rnd.sample(skills, k=min(len(skills), 2))
    verbs = ["Built", "Developed", "Implemented", "Designed", "Automated", "Optimised"]
    ss = " and ".join(disp(x) for x in s)
    return f"{rnd.choice(verbs)} solutions using {ss}; {_metric(rnd)}."


_GENERIC_TITLE = {"Data Scientist": "Analyst", "Machine Learning Engineer": "Engineer", "Data Analyst": "Analyst", "Backend Developer": "Software Engineer",
                  "Frontend Developer": "Software Engineer", "Full Stack Developer": "Software Engineer", "DevOps Engineer": "Engineer", "Business Analyst": "Analyst"}


def build_resumes(n: int = 480, seed: int = 42) -> pd.DataFrame:
    rnd = random.Random(seed + 2)
    roles = list(ROLES)
    rows = []
    for i in range(n):
        role = roles[i % len(roles)]
        info = ROLES[role]
        n_core = rnd.randint(max(2, len(info["core"]) - 6), len(info["core"]))
        skills = rnd.sample(info["core"], n_core) + rnd.sample(info["extra"], rnd.randint(1, 4))
        # noise: skills from other roles (real resumes are messy and roles overlap)
        other = rnd.choice(info["related_roles"]) if rnd.random() < 0.45 else rnd.choice([r for r in roles if r != role])
        k_noise = rnd.randint(2, 5) if rnd.random() < 0.4 else rnd.randint(1, 3)
        skills += rnd.sample(ROLES[other]["core"], min(k_noise, len(ROLES[other]["core"])))
        skills = list(dict.fromkeys(skills))
        yrs = rnd.choice([0, 0, 1, 2, 2, 3, 4, 6])
        name = f"{rnd.choice(_FIRST)} {rnd.choice(_LAST)}"
        # job titles are often generic on real resumes -> do not leak the label
        title = info["title"] if rnd.random() < 0.3 else _GENERIC_TITLE[role]
        lines = [f"{name}", "Email: candidate@example.com | Phone: +91-XXXXXXXXXX", ""]
        lines += ["Summary",
                  f"{'Fresher' if yrs == 0 else str(yrs) + '+ years experienced'} {title} skilled in "
                  f"{', '.join(disp(s) for s in skills[:4])}. Passionate about solving real problems with data and software.", ""]
        lines += ["Skills", ", ".join(disp(s) for s in skills), ""]
        if yrs > 0:
            lines.append("Experience")
            for j in range(1 if yrs < 3 else 2):
                y_end = 2025 - j * 2
                lines.append(f"{title} - {rnd.choice(_COMP)} ({y_end - max(1, yrs // (j + 1))}-{y_end})")
                for _ in range(rnd.randint(2, 3)):
                    lines.append("- " + _bullet(rnd, skills))
            lines.append("")
        else:
            lines += ["Experience", f"Intern - {rnd.choice(_COMP)} (2024)", "- " + _bullet(rnd, skills), ""]
        lines.append("Projects")
        for pname in rnd.sample(_PROJ_NAMES[role], 2):
            lines.append(f"{pname}")
            lines.append("- " + _bullet(rnd, skills))
            lines.append(f"- Technologies: {', '.join(disp(s) for s in rnd.sample(skills, k=min(4, len(skills))))}")
        lines += ["", "Education", f"{rnd.choice(_DEGREES)}, {rnd.choice(_COLLEGES)} ({rnd.choice([2019, 2021, 2023, 2024])})", ""]
        if rnd.random() < 0.6:
            lines += ["Certifications", f"{rnd.choice(['Coursera Machine Learning Specialization', 'AWS Cloud Practitioner', 'Google Data Analytics Certificate', 'Oracle Java SE Certification', 'Microsoft Azure Fundamentals'])}", ""]
        rows.append(dict(resume_id=f"R{i+1:04d}", category=role, years_experience=yrs, text="\n".join(lines), source="synthetic"))
    return pd.DataFrame(rows)
