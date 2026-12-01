import pandas as pd
import pytest

from job_resume_matching.data import (
    RAW_JOBS_FILE,
    RAW_ML_JOBS_FILE,
    RAW_RESUMES_FILE,
    build_jobs,
    build_resumes,
    load_raw,
)


def _df1() -> pd.DataFrame:
    return pd.DataFrame({"title": ["Analyst", "Blank", "Missing"], "description": ["does analysis", "   ", None]})


def _ml_jobs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "job_title": ["ML Engineer", "Data Engineer"],
            "job_description_text": ["builds models", "builds pipelines"],
            "company_name": ["Acme", "Globex"],
            "company_address_locality": ["Austin", None],
            "company_address_region": ["TX", "NV"],
        }
    )


def test_build_jobs_uses_one_schema_labels_sources_and_drops_blank_text():
    jobs = build_jobs(_df1(), _ml_jobs())
    assert list(jobs.columns) == ["job_title", "job_text", "company_name", "location", "source"]
    assert jobs["job_title"].tolist() == ["Analyst", "ML Engineer", "Data Engineer"]
    assert jobs["source"].tolist() == ["df1", "ml_jobs", "ml_jobs"]
    assert jobs["location"].tolist()[1:] == ["Austin, TX", ", NV"]
    assert jobs.index.tolist() == [0, 1, 2]


def test_build_resumes_drops_missing_and_blank_text():
    raw = pd.DataFrame({"category": ["a", "b", "c"], "text_cv": ["real text", " ", None]})
    assert build_resumes(raw)["category"].tolist() == ["a"]


def test_load_raw_reads_the_three_files(tmp_path):
    _df1().to_csv(tmp_path / RAW_JOBS_FILE, index=False)
    _ml_jobs().to_csv(tmp_path / RAW_ML_JOBS_FILE, index=False)
    pd.DataFrame({"category": ["sales"], "text_cv": ["resume text"]}).to_csv(tmp_path / RAW_RESUMES_FILE, index=False)
    jobs, resumes = load_raw(tmp_path)
    assert len(jobs) == 3
    assert resumes["category"].tolist() == ["sales"]


def test_load_raw_names_the_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_raw(tmp_path)
    message = str(error.value)
    assert RAW_JOBS_FILE in message and RAW_RESUMES_FILE in message and "data/README.md" in message
