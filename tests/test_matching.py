import numpy as np
import pandas as pd
import pytest

from job_resume_matching.matching import (
    RESULT_COLUMNS,
    _cosine_matrix,
    candidate_jobs,
    job_embeddings,
    match_sbert,
    match_tfidf,
)

from .conftest import KeywordEncoder, make_jobs


def _lowered(jobs: pd.DataFrame) -> pd.Series:
    return jobs["job_text"].str.lower()


def _best_titles(matches: pd.DataFrame) -> dict[int, str]:
    return matches[matches["rank"] == 1].set_index("resume_id")["job_title"].to_dict()


def test_candidate_jobs_applies_the_category_filter():
    jobs = make_jobs()  # 4 data engineering jobs (python, sql, pipeline, etl ...) and 4 marketing jobs
    pool = candidate_jobs(jobs, _lowered(jobs), "information technology", min_jobs=1)
    assert set(pool["job_title"].str.split().str[0]) == {"Data"}


def test_candidate_jobs_falls_back_to_all_jobs_when_the_filter_leaves_too_few():
    jobs = make_jobs()
    pool = candidate_jobs(jobs, _lowered(jobs), "information technology", min_jobs=300)
    assert len(pool) == len(jobs)


def test_candidate_jobs_without_a_filter_uses_all_jobs():
    jobs = make_jobs()
    assert len(candidate_jobs(jobs, _lowered(jobs), "other", min_jobs=1)) == len(jobs)


def test_candidate_jobs_cap_is_a_reproducible_sample():
    jobs = make_jobs()
    first = candidate_jobs(jobs, _lowered(jobs), "other", max_jobs=3, min_jobs=1)
    second = candidate_jobs(jobs, _lowered(jobs), "other", max_jobs=3, min_jobs=1)
    assert len(first) == 3
    assert first["job_id"].tolist() == second["job_id"].tolist()


def test_tfidf_ranks_the_topically_closest_job_first(jobs, resumes):
    matches = match_tfidf(resumes, jobs, top_k=3)
    best = _best_titles(matches)
    assert best[0].startswith("Data Engineer")
    assert best[1].startswith("Data Engineer")
    assert best[2].startswith("Marketing Lead")


def test_tfidf_output_shape_order_and_score_range(jobs, resumes):
    matches = match_tfidf(resumes, jobs, top_k=3)
    assert list(matches.columns) == RESULT_COLUMNS
    assert len(matches) == len(resumes) * 3
    assert matches["score"].between(0, 1).all()
    assert matches[["resume_id", "rank"]].values.tolist() == sorted(matches[["resume_id", "rank"]].values.tolist())
    for _, group in matches.groupby("resume_id"):
        assert group["score"].is_monotonic_decreasing


def test_tfidf_top_k_larger_than_the_pool_returns_the_whole_pool(jobs, resumes):
    matches = match_tfidf(resumes, jobs, top_k=50)
    assert matches.groupby("resume_id").size().eq(len(jobs)).all()


def test_tfidf_job_ids_point_back_to_the_input_jobs(jobs, resumes):
    matches = match_tfidf(resumes, jobs, top_k=2)
    lookup = jobs.set_index("job_id")["job_title"]
    assert (matches["job_id"].map(lookup) == matches["job_title"]).all()


def test_tfidf_chunking_does_not_change_the_result(jobs, resumes):
    whole = match_tfidf(resumes, jobs, top_k=3, chunk_size=1000)
    chunked = match_tfidf(resumes, jobs, top_k=3, chunk_size=1)
    pd.testing.assert_frame_equal(whole, chunked)


def test_tfidf_rejects_an_empty_job_list(resumes):
    with pytest.raises(ValueError, match="No jobs"):
        match_tfidf(resumes, make_jobs().iloc[0:0])


def test_cosine_matrix_is_scale_invariant_and_safe_for_zero_vectors():
    a = np.array([[1.0, 0.0], [0.0, 0.0]])
    b = np.array([[5.0, 0.0], [0.0, 3.0]])
    result = _cosine_matrix(a, b)
    assert result[0].tolist() == [1.0, 0.0]
    assert result[1].tolist() == [0.0, 0.0]


def test_sbert_ranks_the_closest_job_first_and_uses_the_given_encoder(jobs, resumes):
    matches = match_sbert(resumes, jobs, KeywordEncoder(), top_k=3)
    best = _best_titles(matches)
    assert best[0].startswith("Data Engineer")
    assert best[2].startswith("Marketing Lead")
    assert list(matches.columns) == RESULT_COLUMNS
    assert len(matches) == len(resumes) * 3


def test_job_embeddings_are_cached_and_reused(tmp_path, jobs):
    encoder = KeywordEncoder()
    first = job_embeddings(jobs, encoder, cache_dir=tmp_path)
    second = job_embeddings(jobs, encoder, cache_dir=tmp_path)
    assert encoder.calls == [len(jobs)]  # the second call came from the cache
    np.testing.assert_array_equal(first, second)


def test_job_embedding_cache_is_not_reused_when_job_texts_change(tmp_path, jobs):
    encoder = KeywordEncoder()
    job_embeddings(jobs, encoder, cache_dir=tmp_path)
    changed = jobs.copy()
    changed.loc[0, "job_text"] = changed.loc[0, "job_text"] + " extra words"
    job_embeddings(changed, encoder, cache_dir=tmp_path)
    assert encoder.calls == [len(jobs), len(jobs)]
    assert len(list(tmp_path.glob("*.npy"))) == 2
