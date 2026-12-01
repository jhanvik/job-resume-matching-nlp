import pandas as pd

from job_resume_matching.config import FALLBACK_SKILLS
from job_resume_matching.skills import GAP_COLUMNS, add_skill_gap, extract_skills, skills_for_category


def test_extract_skills_matches_whole_tokens_only():
    skills = ["sql", "python", "ci/cd", "power bi"]
    assert extract_skills("Strong MySQL and Python, CI/CD pipelines, Power BI", skills) == {
        "python",
        "ci/cd",
        "power bi",
    }


def test_extract_skills_is_case_insensitive_and_handles_non_strings():
    assert extract_skills("PYTHON", ["python"]) == {"python"}
    assert extract_skills(None, ["python"]) == set()


def test_known_limitation_single_letter_skill_matches_inside_symbols():
    # "r" is matched as a standalone token, so the "R" in "R&D" counts as the R language.
    assert extract_skills("worked in R&D", ["r"]) == {"r"}


def test_unknown_category_uses_the_fallback_skill_list():
    assert skills_for_category("no such category") == FALLBACK_SKILLS


def _frames():
    resumes = pd.DataFrame({"resume_id": [0], "text_cv": ["I know python and sql"]})
    jobs = pd.DataFrame({"job_id": [7], "job_text": ["needs python, sql and docker"]})
    matches = pd.DataFrame(
        {
            "resume_id": [0],
            "job_id": [7],
            "rank": [1],
            "score": [0.5],
            "resume_category_norm": ["data science"],
        }
    )
    return matches, resumes, jobs


def test_add_skill_gap_lists_what_the_job_wants_and_the_resume_lacks():
    matches, resumes, jobs = _frames()
    result = add_skill_gap(matches, resumes, jobs).iloc[0]
    assert result["resume_skills"] == "python, sql"
    assert result["job_skills"] == "docker, python, sql"
    assert result["missing_skills"] == "docker"
    assert result["missing_skills_count"] == 1


def test_add_skill_gap_keeps_input_columns_and_handles_no_matches():
    matches, resumes, jobs = _frames()
    result = add_skill_gap(matches.iloc[0:0], resumes, jobs)
    assert list(result.columns) == [*matches.columns, *GAP_COLUMNS]
    assert result.empty
