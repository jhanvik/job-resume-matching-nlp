"""Command line entry point: python -m job_resume_matching run --method tfidf"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from job_resume_matching.config import MAX_JOBS_PER_CATEGORY, RANDOM_STATE, SBERT_MODEL, TOP_K
from job_resume_matching.data import load_raw
from job_resume_matching.matching import load_sbert_encoder, match_sbert, match_tfidf
from job_resume_matching.preprocess import prepare_jobs, prepare_resumes
from job_resume_matching.skills import add_skill_gap


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="job_resume_matching", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="clean the data, match resumes to jobs and add the skill gap")
    run.add_argument("--method", choices=["tfidf", "sbert"], default="tfidf")
    run.add_argument("--data-dir", type=Path, default=Path("data"), help="folder with the three raw CSV files")
    run.add_argument("--out-dir", type=Path, default=Path("outputs"), help="where result CSVs are written")
    run.add_argument("--top-k", type=int, default=TOP_K)
    run.add_argument("--max-jobs", type=int, default=MAX_JOBS_PER_CATEGORY, help="cap on jobs per category pool")
    run.add_argument("--sample-resumes", type=int, default=None, help="match only a random sample of resumes")
    run.add_argument("--sbert-model", default=SBERT_MODEL)
    return parser


def run(args: argparse.Namespace) -> int:
    jobs_raw, resumes_raw = load_raw(args.data_dir)
    jobs = prepare_jobs(jobs_raw)
    resumes = prepare_resumes(resumes_raw)
    if args.sample_resumes is not None:
        resumes = resumes.sample(n=min(args.sample_resumes, len(resumes)), random_state=RANDOM_STATE)

    if args.method == "tfidf":
        matches = match_tfidf(resumes, jobs, top_k=args.top_k, max_jobs=args.max_jobs)
    else:
        encoder = load_sbert_encoder(args.sbert_model)
        matches = match_sbert(
            resumes,
            jobs,
            encoder,
            model_name=args.sbert_model,
            top_k=args.top_k,
            max_jobs=args.max_jobs,
            cache_dir=args.out_dir / "cache",
        )
    with_gap = add_skill_gap(matches, resumes, jobs)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    matches_path = args.out_dir / f"matches_{args.method}.csv"
    gap_path = args.out_dir / f"matches_{args.method}_with_skill_gap.csv"
    matches.to_csv(matches_path, index=False)
    with_gap.to_csv(gap_path, index=False)

    print(f"{len(matches)} matches for {matches['resume_id'].nunique()} resumes")
    print(matches["score"].describe().round(4).to_string())
    print(f"wrote {matches_path} and {gap_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    return run(args)
