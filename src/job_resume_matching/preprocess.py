"""Text cleaning, de-duplication and filtering (logic from notebook 02)."""

from __future__ import annotations

import logging
import re

import pandas as pd

from job_resume_matching.categories import normalize_category
from job_resume_matching.config import ACADEMIC_EXCLUDE, EXCLUDE_TITLES, MIN_TEXT_LEN

logger = logging.getLogger(__name__)

_EXCLUDE_TITLE_PATTERN = "|".join(re.escape(title) for title in EXCLUDE_TITLES)


def clean_text(text: object) -> str:
    """Strip HTML tags, decode &amp; and collapse whitespace."""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("&amp;", "&")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_jobs(jobs: pd.DataFrame, min_len: int = MIN_TEXT_LEN) -> pd.DataFrame:
    """Clean job text, drop duplicates, very short texts and excluded roles.

    job_id is assigned before any rows are removed, so it always points back to the row in the input.
    """
    jobs = jobs.reset_index(drop=True).copy()
    jobs["job_id"] = jobs.index
    jobs["job_title"] = jobs["job_title"].fillna("").apply(clean_text)
    jobs["job_text"] = jobs["job_text"].fillna("").apply(clean_text)
    start = len(jobs)

    jobs = jobs.drop_duplicates(subset=["job_title", "job_text"])
    jobs = jobs[jobs["job_text"].str.len() >= min_len]
    after_dedupe = len(jobs)

    titles = jobs["job_title"].str.lower()
    jobs = jobs[~titles.str.contains(_EXCLUDE_TITLE_PATTERN, na=False)]
    after_titles = len(jobs)

    titles = jobs["job_title"].str.lower()
    jobs = jobs[~titles.str.contains(ACADEMIC_EXCLUDE, regex=True, na=False)]

    logger.info(
        "jobs: %d in, %d after de-duplication and length filter, %d after title exclusions, %d after academic filter",
        start,
        after_dedupe,
        after_titles,
        len(jobs),
    )
    return jobs.reset_index(drop=True)


def prepare_resumes(resumes: pd.DataFrame, min_len: int = MIN_TEXT_LEN) -> pd.DataFrame:
    """Clean resume text, drop duplicates and short texts, and add the normalized category."""
    resumes = resumes.reset_index(drop=True).copy()
    resumes["resume_id"] = resumes.index
    resumes["text_cv"] = resumes["text_cv"].fillna("").apply(clean_text)
    resumes["category"] = resumes["category"].fillna("unknown").str.lower().str.strip()
    start = len(resumes)

    resumes = resumes.drop_duplicates(subset=["category", "text_cv"])
    resumes = resumes[resumes["text_cv"].str.len() >= min_len].copy()
    resumes["category_norm"] = resumes["category"].apply(normalize_category)

    logger.info("resumes: %d in, %d after de-duplication and length filter", start, len(resumes))
    return resumes.reset_index(drop=True)
