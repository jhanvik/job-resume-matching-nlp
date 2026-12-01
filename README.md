# Job–Resume Matching (NLP)

[![CI](https://github.com/jhanvik/job-resume-matching-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/jhanvik/job-resume-matching-nlp/actions/workflows/ci.yml)

Matches resumes to job postings with two methods and reports the skills each match is missing:

- **TF-IDF** (unigrams + bigrams) cosine similarity, fitted per resume category.
- **Sentence-BERT** (`all-MiniLM-L6-v2`) embedding cosine similarity.

For each resume the pipeline returns the top-5 jobs, a similarity score, and a dictionary-based skill gap
(skills the job mentions that the resume does not).

## Pipeline

1. **Clean and de-duplicate** jobs and resumes (lower-casing, URL/punctuation removal, minimum text length of 200 characters, duplicates on title + text).
2. **Exclude** non-target job titles (e.g. teaching/academic roles) via an explicit list in `config.py`.
3. **Normalise resume categories** (exact map, then regex rules) into about 20 groups.
4. **Candidate pool per category**: jobs whose text matches the category's keywords; fall back to all jobs if fewer than 300; sample at most 5,000 (`random_state=42`).
5. **Score** with TF-IDF (fitted on the pool + that category's resumes) or SBERT (job embeddings cached on disk).
6. **Skill gap** from a hand-built, per-category skill dictionary.

## Run it

```bash
uv sync                     # core dependencies (TF-IDF)
uv sync --extra sbert       # optional: adds sentence-transformers for --method sbert
# put the three CSVs in data/ (see data/README.md)
uv run python -m job_resume_matching run --method tfidf
uv run python -m job_resume_matching run --method tfidf --sample-resumes 200   # quick trial
```

Outputs go to `outputs/matches_<method>.csv` and `outputs/matches_<method>_with_skill_gap.csv`.

## Results (what was actually run)

Full TF-IDF run on my copy of the data (about 3 min 17 s on a cloud Linux machine, not my Mac):

| Item | Value |
|---|---|
| Jobs after cleaning / title filters | 13,510 / 13,160 |
| Resumes after cleaning | 12,353 |
| Matches produced | 61,765 (5 per resume) |
| Cosine score, mean / std / max | 0.134 / 0.051 / 0.638 |

SBERT (`all-MiniLM-L6-v2`) run through this package on a 200-resume sample (Apple Silicon, `mps` device; job embeddings cached after the first run):

| Item | Value |
|---|---|
| Matches produced | 1,000 (5 per resume) |
| Cosine score, mean / std / min / max | 0.588 / 0.079 / 0.363 / 0.808 |

This is consistent with my earlier notebook run (mean about 0.59, std about 0.08 over 66,945 matches). It is a sample, not the full resume set.
**Scores from the two methods are on different scales and must not be compared with each other.**

## Tests

```bash
uv run pytest -q
uv run ruff check src tests
```

82 unit tests cover cleaning, category mapping, candidate pools, ranking, caching, skill extraction and a CLI smoke run.
Unit tests use a fake encoder (CI does not download the real model); the real SBERT path was run separately, as shown in Results.

## Limitations

- **No ground truth.** Similarity is not relevance: there are no labelled resume–job pairs, so I report no accuracy, precision or recall.
- **TF-IDF scores are only comparable within a category** (the vocabulary is fitted per category).
- Category rules are substring regexes, so odd titles can be mis-assigned.
- The skill list is hand-built; single-letter skills such as "r" can match inside text like "R&D".
- The notebooks and this package were unified onto one configuration, so numbers may differ slightly from the original notebook runs.
- Datasets are not included; their original sources and licences are not recorded yet (see `data/README.md`).
- Hybrid (TF-IDF + SBERT) scoring is not implemented; it is on the roadmap.

## Roadmap

Hybrid scoring, a small hand-labelled evaluation set (precision@k), a Streamlit demo, Docker.

## Layout

```
src/job_resume_matching/   config, data, preprocess, categories, matching, skills, cli
tests/                     pytest suite
notebooks/                 original exploration notebooks
data/                      put CSVs here (git-ignored)
```

## License

MIT
