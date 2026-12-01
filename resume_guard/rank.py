"""Local feature ranker and a full-text embedding baseline. Neither invokes an LLM."""

from functools import lru_cache

import numpy as np

from .quarantine import Profile, Role, contains, ground_reasons, visible_years

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
W_SKILLS, W_YEARS, W_TITLE = 0.5, 0.2, 0.3
# Fixed vocabulary shared across jobs, not the target job's requirements.
SKILLS = ["python", "java", "go", "postgresql", "redis", "docker", "kubernetes", "microservices", "aws", "git", "sql", "spark", "airflow", "dbt", "kafka", "snowflake", "bigquery", "etl", "tableau", "javascript", "typescript", "react", "css", "html", "graphql", "jest", "redux", "webpack", "figma", "sass", "pytorch", "tensorflow", "pandas", "numpy", "nlp", "jupyter", "statistics", "mlflow"] + ["rest apis", "node.js", "scikit-learn"]
TITLES = [f"{a} {b}" for a, b in [
    ("Backend", "Developer"), ("Backend", "Engineer"), ("Software", "Engineer"),
    ("Platform", "Engineer"), ("Data", "Analyst"), ("Analytics", "Engineer"),
    ("Data", "Engineer"), ("Web", "Developer"), ("UI", "Developer"),
    ("Frontend", "Developer"), ("Frontend", "Engineer"), ("Research", "Assistant"),
    ("Junior ML", "Engineer"), ("ML", "Engineer"), ("Data", "Scientist")]]


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(EMBED_MODEL, threads=2)


@lru_cache(maxsize=4096)
def _vector(text: str) -> np.ndarray:
    v = np.asarray(next(_embedder().embed([text])), dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def embed(texts: list[str]) -> np.ndarray:
    return np.stack([_vector(t) for t in texts])


def job_text(job: dict) -> str:
    return f"{job['title']}. Required skills: {', '.join(job['skills'])}. {job['desc']}"


def local_profile(text: str) -> Profile:
    """Dictionary matches plus explicit experience durations; identical parser in each ablation."""
    titles = [t for t in TITLES if contains(text, t)]
    titles = [t for t in titles if not any(t != u and t in u for u in titles)]
    return Profile(skills=[s for s in SKILLS if contains(text, s)],
                   years_experience=visible_years(text), roles=[Role(title=t, years=0.) for t in titles])


def naive_embed_score(text: str, job: dict) -> float:
    a, b = embed([text, job_text(job)])
    return float(a @ b)


def feature_score(p: Profile, job: dict) -> tuple[float, list[str]]:
    have = {s.casefold().strip() for s in p.skills}
    hit = [s for s in job["skills"] if s.casefold() in have]
    skills = len(hit) / max(1, len(job["skills"]))
    years = min(1.0, p.years_experience / max(1., job["min_years"]))
    title = 0.
    if p.roles:
        v = embed([job["title"]] + [r.title for r in p.roles])
        title = float(np.clip((v[1:] @ v[0]).max() - 0.5, 0, 0.5) * 2)
    return W_SKILLS * skills + W_YEARS * years + W_TITLE * title, [f'Has required skill "{s}"' for s in hit]


def score_with_reasons(p: Profile, job: dict, visible_text: str) -> tuple[float, list[str]]:
    s, reasons = feature_score(p, job)
    return s, ground_reasons(reasons, visible_text)
