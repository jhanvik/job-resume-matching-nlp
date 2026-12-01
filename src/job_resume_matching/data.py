"""Load the raw datasets and put jobs into one schema (logic from notebook 01)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_JOBS_FILE = "df1.csv"
RAW_ML_JOBS_FILE = "1000_ml_jobs_us.csv"
RAW_RESUMES_FILE = "preprocessed_dataset.csv"

JOB_COLUMNS = ["job_title", "job_text", "company_name", "location", "source"]


def build_jobs(df1: pd.DataFrame, ml_jobs: pd.DataFrame) -> pd.DataFrame:
    """Combine the two job sources into one schema and drop rows without any job text.

    df1 has only title and description; ml_jobs also has company and location columns.
    """
    jobs_a = df1.rename(columns={"title": "job_title", "description": "job_text"}).assign(
        company_name=None, location=None, source="df1"
    )
    jobs_b = pd.DataFrame(
        {
            "job_title": ml_jobs["job_title"],
            "job_text": ml_jobs["job_description_text"],
            "company_name": ml_jobs["company_name"],
            "location": ml_jobs["company_address_locality"].fillna("")
            + ", "
            + ml_jobs["company_address_region"].fillna(""),
            "source": "ml_jobs",
        }
    )
    jobs = pd.concat([jobs_a[JOB_COLUMNS], jobs_b[JOB_COLUMNS]], ignore_index=True)
    return _drop_blank(jobs, "job_text")


def build_resumes(resumes: pd.DataFrame) -> pd.DataFrame:
    """Drop resumes without any text."""
    return _drop_blank(resumes, "text_cv")


def _drop_blank(df: pd.DataFrame, column: str) -> pd.DataFrame:
    df = df.dropna(subset=[column])
    df = df[df[column].astype(str).str.strip().astype(bool)]
    return df.reset_index(drop=True)


def load_raw(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the three raw CSV files from data_dir and return (jobs, resumes)."""
    data_dir = Path(data_dir)
    paths = {name: data_dir / name for name in (RAW_JOBS_FILE, RAW_ML_JOBS_FILE, RAW_RESUMES_FILE)}
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing in {data_dir}: {', '.join(missing)}. See data/README.md for what each file is and where to put it."
        )
    jobs = build_jobs(pd.read_csv(paths[RAW_JOBS_FILE]), pd.read_csv(paths[RAW_ML_JOBS_FILE]))
    resumes = build_resumes(pd.read_csv(paths[RAW_RESUMES_FILE]))
    return jobs, resumes
