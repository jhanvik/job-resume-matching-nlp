import pandas as pd

from job_resume_matching.preprocess import clean_text, prepare_jobs, prepare_resumes

from .conftest import make_text

LONG = make_text(["alpha", "beta", "gamma"], repeat=20)


def test_clean_text_removes_html_decodes_ampersand_and_collapses_whitespace():
    assert clean_text("<p>Fish &amp;   Chips</p>\n\n<br/>fresh") == "Fish & Chips fresh"


def test_clean_text_handles_missing_values():
    assert clean_text(None) == "None"  # str() of the value, as in the notebook
    assert clean_text("  x  ") == "x"


def _raw_jobs() -> pd.DataFrame:
    rows = [
        ("Data Scientist", LONG + " one", None, None, "df1"),  # kept, id 0
        ("Data Scientist", LONG + " one", None, None, "df1"),  # exact duplicate of id 0
        ("Analyst", "too short", None, None, "df1"),  # shorter than 200 characters
        ("Warehouse Associate", LONG + " two", None, None, "df1"),  # excluded title
        ("Assistant Professor of Math", LONG + " three", None, None, "df1"),  # academic title
        ("ML Engineer", LONG + " four", None, None, "ml_jobs"),  # kept, id 5
    ]
    return pd.DataFrame(rows, columns=["job_title", "job_text", "company_name", "location", "source"])


def test_prepare_jobs_filters_and_keeps_ids_pointing_at_input_rows():
    jobs = prepare_jobs(_raw_jobs())
    assert jobs["job_title"].tolist() == ["Data Scientist", "ML Engineer"]
    assert jobs["job_id"].tolist() == [0, 5]
    assert jobs.index.tolist() == [0, 1]


def test_prepare_jobs_cleans_text_before_comparing_duplicates():
    raw = _raw_jobs().iloc[[0]].copy()
    messy = raw.copy()
    messy["job_text"] = "<b>" + raw["job_text"].iloc[0] + "</b>   "
    jobs = prepare_jobs(pd.concat([raw, messy], ignore_index=True))
    assert len(jobs) == 1


def test_prepare_resumes_cleans_normalizes_category_and_drops_short_and_duplicates():
    raw = pd.DataFrame(
        {
            "category": [" Data Science ", "data science", "Sales", None],
            "text_cv": [LONG, LONG, "short", LONG + " unique"],
        }
    )
    resumes = prepare_resumes(raw)
    assert resumes["category"].tolist() == ["data science", "unknown"]
    assert resumes["category_norm"].tolist() == ["data science", "other"]
    assert resumes["resume_id"].tolist() == [0, 3]
