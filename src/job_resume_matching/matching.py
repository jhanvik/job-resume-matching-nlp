"""Category-aware candidate pools plus TF-IDF and SBERT matching (logic from notebooks 02 and 03)."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from job_resume_matching.config import (
    CATEGORY_FILTERS,
    MAX_JOBS_PER_CATEGORY,
    MIN_JOBS_AFTER_FILTER,
    RANDOM_STATE,
    SBERT_MODEL,
    TFIDF_PARAMS,
    TOP_K,
)

logger = logging.getLogger(__name__)

RESULT_COLUMNS = [
    "resume_id",
    "resume_category_raw",
    "resume_category_norm",
    "rank",
    "score",
    "job_id",
    "job_title",
    "company_name",
    "location",
    "source",
]


class Encoder(Protocol):
    """Anything with a SentenceTransformer-style encode method (tests use a small fake)."""

    def encode(self, sentences: list[str], batch_size: int = 64, show_progress_bar: bool = False) -> np.ndarray: ...


def candidate_jobs(
    jobs: pd.DataFrame,
    lowered_text: pd.Series,
    category: str,
    *,
    max_jobs: int | None = MAX_JOBS_PER_CATEGORY,
    min_jobs: int = MIN_JOBS_AFTER_FILTER,
) -> pd.DataFrame:
    """Return the jobs a resume of this category is matched against.

    Keep jobs whose text matches the category's keyword pattern (if it has one). If fewer than min_jobs
    remain, fall back to all jobs. If more than max_jobs remain, take a reproducible random sample.
    """
    pool = jobs
    pattern = CATEGORY_FILTERS.get(category)
    if pattern is not None:
        pool = jobs[lowered_text.str.contains(pattern, regex=True, na=False)]
    if len(pool) < min_jobs:
        pool = jobs
    if max_jobs is not None and len(pool) > max_jobs:
        pool = pool.sample(max_jobs, random_state=RANDOM_STATE)
    return pool


def _top_k(similarity: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, similarity.shape[1])
    order = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    scores = np.take_along_axis(similarity, order, axis=1)
    # Cosine similarity can exceed 1 by floating-point error (e.g. 1.0000000000000002); cap it.
    return order, np.minimum(scores, 1.0)


def _rows(group: pd.DataFrame, pool: pd.DataFrame, order: np.ndarray, scores: np.ndarray, category: str) -> list[dict]:
    rows = []
    for i, resume in enumerate(group.itertuples(index=False)):
        for rank, (position, score) in enumerate(zip(order[i], scores[i], strict=True), start=1):
            job = pool.iloc[position]
            rows.append(
                {
                    "resume_id": int(resume.resume_id),
                    "resume_category_raw": resume.category,
                    "resume_category_norm": category,
                    "rank": rank,
                    "score": float(score),
                    "job_id": int(job["job_id"]),
                    "job_title": job["job_title"],
                    "company_name": job["company_name"],
                    "location": job["location"],
                    "source": job["source"],
                }
            )
    return rows


def _result_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    return frame.sort_values(["resume_id", "rank"]).reset_index(drop=True)


def _reset_jobs(jobs: pd.DataFrame) -> pd.DataFrame:
    if jobs.empty:
        raise ValueError("No jobs to match against.")
    return jobs.reset_index(drop=True)


def match_tfidf(
    resumes: pd.DataFrame,
    jobs: pd.DataFrame,
    *,
    top_k: int = TOP_K,
    max_jobs: int | None = MAX_JOBS_PER_CATEGORY,
    min_jobs: int = MIN_JOBS_AFTER_FILTER,
    chunk_size: int = 1000,
) -> pd.DataFrame:
    """Top-k jobs per resume by TF-IDF cosine similarity inside each category's candidate pool.

    TF-IDF is fitted once per category on the pool's jobs and that category's resumes together, so both
    live in the same vocabulary. Scores are therefore only comparable within a category.
    """
    jobs = _reset_jobs(jobs)
    lowered = jobs["job_text"].str.lower()
    rows: list[dict] = []
    for category, group in resumes.groupby("category_norm", sort=True):
        group = group.reset_index(drop=True)
        pool = candidate_jobs(jobs, lowered, category, max_jobs=max_jobs, min_jobs=min_jobs)
        logger.info("tfidf | %s | %d resumes | %d candidate jobs", category, len(group), len(pool))

        vectors = TfidfVectorizer(**TFIDF_PARAMS).fit_transform(
            pd.concat([pool["job_text"], group["text_cv"]], ignore_index=True)
        )
        job_vectors, resume_vectors = vectors[: len(pool)], vectors[len(pool) :]
        for start in range(0, len(group), chunk_size):
            chunk = group.iloc[start : start + chunk_size]
            similarity = cosine_similarity(resume_vectors[start : start + chunk_size], job_vectors)
            order, scores = _top_k(similarity, top_k)
            rows.extend(_rows(chunk, pool, order, scores, category))
    return _result_frame(rows)


def load_sbert_encoder(model_name: str = SBERT_MODEL) -> Encoder:
    """Load a sentence-transformers model (imported lazily so the rest of the package needs no torch)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError("sentence-transformers is not installed. Run: uv sync --extra sbert") from exc
    return SentenceTransformer(model_name)


def _embedding_cache_path(jobs: pd.DataFrame, model_name: str, cache_dir: Path) -> Path:
    digest = hashlib.sha1(model_name.encode())
    for job_id, text in zip(jobs["job_id"], jobs["job_text"], strict=True):
        digest.update(f"{job_id}\x1f{text}\x1e".encode())
    safe_name = model_name.replace("/", "_")
    return cache_dir / f"job_embeddings_{safe_name}_{digest.hexdigest()[:12]}.npy"


def job_embeddings(
    jobs: pd.DataFrame,
    encoder: Encoder,
    *,
    model_name: str = SBERT_MODEL,
    cache_dir: Path | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Embed every job once. The cache file name includes a hash of the model, job ids and texts."""
    cache_path = _embedding_cache_path(jobs, model_name, cache_dir) if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if cached.shape[0] == len(jobs):
            logger.info("loaded cached job embeddings %s", cached.shape)
            return cached
    embeddings = np.asarray(encoder.encode(jobs["job_text"].tolist(), batch_size=batch_size, show_progress_bar=True))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
    return embeddings


def _cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a @ b.T


def match_sbert(
    resumes: pd.DataFrame,
    jobs: pd.DataFrame,
    encoder: Encoder,
    *,
    model_name: str = SBERT_MODEL,
    top_k: int = TOP_K,
    max_jobs: int | None = MAX_JOBS_PER_CATEGORY,
    min_jobs: int = MIN_JOBS_AFTER_FILTER,
    batch_size: int = 64,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Top-k jobs per resume by SBERT cosine similarity inside each category's candidate pool."""
    jobs = _reset_jobs(jobs)
    lowered = jobs["job_text"].str.lower()
    all_job_embeddings = job_embeddings(
        jobs, encoder, model_name=model_name, cache_dir=cache_dir, batch_size=batch_size
    )
    rows: list[dict] = []
    for category, group in resumes.groupby("category_norm", sort=True):
        group = group.reset_index(drop=True)
        pool = candidate_jobs(jobs, lowered, category, max_jobs=max_jobs, min_jobs=min_jobs)
        logger.info("sbert | %s | %d resumes | %d candidate jobs", category, len(group), len(pool))

        resume_embeddings = np.asarray(
            encoder.encode(group["text_cv"].tolist(), batch_size=batch_size, show_progress_bar=True)
        )
        similarity = _cosine_matrix(resume_embeddings, all_job_embeddings[pool.index.to_numpy()])
        order, scores = _top_k(similarity, top_k)
        rows.extend(_rows(group, pool, order, scores, category))
    return _result_frame(rows)
