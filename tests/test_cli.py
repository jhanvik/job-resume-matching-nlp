import pandas as pd

from job_resume_matching.cli import main
from job_resume_matching.data import RAW_JOBS_FILE, RAW_ML_JOBS_FILE, RAW_RESUMES_FILE

from .conftest import MARKETING_WORDS, PYTHON_WORDS, make_text


def _write_raw_data(folder):
    df1 = pd.DataFrame(
        {
            "title": [f"Data Engineer {i}" for i in range(4)] + [f"Marketing Lead {i}" for i in range(4)],
            "description": [make_text(PYTHON_WORDS + [f"alpha{i}"]) for i in range(4)]
            + [make_text(MARKETING_WORDS + [f"beta{i}"]) for i in range(4)],
        }
    )
    ml_jobs = pd.DataFrame(
        {
            "job_title": ["ML Engineer"],
            "job_description_text": [make_text(PYTHON_WORDS + ["gamma"])],
            "company_name": ["Acme"],
            "company_address_locality": ["Austin"],
            "company_address_region": ["TX"],
        }
    )
    resumes = pd.DataFrame(
        {
            "category": ["data science", "data science", "public relations"],
            "text_cv": [make_text(PYTHON_WORDS + [f"cv{i}"]) for i in range(2)] + [make_text(MARKETING_WORDS + ["cv"])],
        }
    )
    df1.to_csv(folder / RAW_JOBS_FILE, index=False)
    ml_jobs.to_csv(folder / RAW_ML_JOBS_FILE, index=False)
    resumes.to_csv(folder / RAW_RESUMES_FILE, index=False)


def test_run_tfidf_writes_matches_and_skill_gap_files(tmp_path, capsys):
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    data_dir.mkdir()
    _write_raw_data(data_dir)

    code = main(["run", "--method", "tfidf", "--data-dir", str(data_dir), "--out-dir", str(out_dir), "--top-k", "2"])

    assert code == 0
    matches = pd.read_csv(out_dir / "matches_tfidf.csv")
    with_gap = pd.read_csv(out_dir / "matches_tfidf_with_skill_gap.csv")
    assert len(matches) == 3 * 2
    assert matches["resume_id"].nunique() == 3
    assert {"missing_skills", "missing_skills_count"} <= set(with_gap.columns)
    assert "6 matches for 3 resumes" in capsys.readouterr().out


def test_run_sample_resumes_limits_the_resumes_matched(tmp_path):
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    data_dir.mkdir()
    _write_raw_data(data_dir)
    main(["run", "--data-dir", str(data_dir), "--out-dir", str(out_dir), "--top-k", "1", "--sample-resumes", "2"])
    assert pd.read_csv(out_dir / "matches_tfidf.csv")["resume_id"].nunique() == 2
