"""Dictionary-based skill extraction and skill-gap analysis (logic from notebook 03)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cache

import pandas as pd

from job_resume_matching.config import FALLBACK_SKILLS, SKILLS_BY_CATEGORY

GAP_COLUMNS = ["resume_skills", "job_skills", "missing_skills", "missing_skills_count"]


@cache
def _skill_pattern(skill: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)")


def skills_for_category(category: str) -> list[str]:
    return SKILLS_BY_CATEGORY.get(category, FALLBACK_SKILLS)


def extract_skills(text: object, skills: Iterable[str]) -> set[str]:
    """Return the skills from the list that appear in the text as whole tokens.

    This is plain string matching: a short skill such as "r" also matches in "R&D".
    """
    lowered = str(text).lower()
    return {skill for skill in skills if _skill_pattern(skill).search(lowered)}


def add_skill_gap(matches: pd.DataFrame, resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """For each match, list the category's skills found in the resume, in the job, and missing from the resume."""
    resume_text = resumes.set_index("resume_id")["text_cv"]
    job_text = jobs.set_index("job_id")["job_text"]
    resume_cache: dict[tuple[int, str], set[str]] = {}
    job_cache: dict[tuple[int, str], set[str]] = {}

    rows = []
    for record in matches.to_dict("records"):
        category = record["resume_category_norm"]
        skills = skills_for_category(category)
        resume_key = (record["resume_id"], category)
        job_key = (record["job_id"], category)
        if resume_key not in resume_cache:
            resume_cache[resume_key] = extract_skills(resume_text.loc[record["resume_id"]], skills)
        if job_key not in job_cache:
            job_cache[job_key] = extract_skills(job_text.loc[record["job_id"]], skills)
        have, need = resume_cache[resume_key], job_cache[job_key]
        missing = need - have
        rows.append(
            {
                **record,
                "resume_skills": ", ".join(sorted(have)),
                "job_skills": ", ".join(sorted(need)),
                "missing_skills": ", ".join(sorted(missing)),
                "missing_skills_count": len(missing),
            }
        )
    return pd.DataFrame(rows, columns=[*matches.columns, *GAP_COLUMNS])
