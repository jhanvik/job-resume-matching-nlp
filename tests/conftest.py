"""Small synthetic datasets shared by the tests. No real resumes or job postings are used."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

PYTHON_WORDS = ["python", "sql", "pipeline", "etl", "warehouse", "pandas", "modeling"]
MARKETING_WORDS = ["marketing", "campaign", "brand", "content", "seo", "audience", "social"]


def make_text(words: list[str], repeat: int = 8) -> str:
    """Build a text of at least 200 characters from a vocabulary (so it passes the length filter)."""
    return " ".join(words * repeat)


def make_jobs(n_each: int = 4) -> pd.DataFrame:
    rows = []
    for i in range(n_each):
        rows.append((f"Data Engineer {i}", make_text(PYTHON_WORDS + [f"alpha{i}"]), "Acme", "Austin, TX", "df1"))
        rows.append((f"Marketing Lead {i}", make_text(MARKETING_WORDS + [f"beta{i}"]), "Globex", "Reno, NV", "ml_jobs"))
    jobs = pd.DataFrame(rows, columns=["job_title", "job_text", "company_name", "location", "source"])
    jobs["job_id"] = jobs.index
    return jobs


def make_resumes() -> pd.DataFrame:
    rows = [
        ("data science", make_text(PYTHON_WORDS + ["analyst"])),
        ("data science", make_text(PYTHON_WORDS + ["scientist"])),
        ("public relations", make_text(MARKETING_WORDS + ["manager"])),
    ]
    resumes = pd.DataFrame(rows, columns=["category", "text_cv"])
    resumes["resume_id"] = resumes.index
    resumes["category_norm"] = "other"  # "other" has no keyword filter, so every job is a candidate
    return resumes


class KeywordEncoder:
    """Deterministic stand-in for a SentenceTransformer: counts a few keywords, so no model download is needed."""

    KEYWORDS = [*PYTHON_WORDS, *MARKETING_WORDS]

    def __init__(self) -> None:
        self.calls: list[int] = []

    def encode(self, sentences: list[str], batch_size: int = 64, show_progress_bar: bool = False) -> np.ndarray:
        self.calls.append(len(sentences))
        return np.array([[text.split().count(word) for word in self.KEYWORDS] for text in sentences], dtype=float)


@pytest.fixture
def jobs() -> pd.DataFrame:
    return make_jobs()


@pytest.fixture
def resumes() -> pd.DataFrame:
    return make_resumes()
