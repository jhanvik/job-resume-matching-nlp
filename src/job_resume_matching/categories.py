"""Map raw resume categories to a smaller set of buckets (exact map first, keyword rules second)."""

from __future__ import annotations

import re

from job_resume_matching.config import EXACT_MAP, RULES


def normalize_category(category: str) -> str:
    """Return the bucket for a raw category, or "other" when nothing matches.

    The keyword rules are substring regexes written by hand, so short tokens such as "ai" can match inside
    longer words. On the dataset this project was built with, every category is found in EXACT_MAP and the
    rules never run; see tests/test_categories.py.
    """
    category = str(category).strip().lower()
    if category in EXACT_MAP:
        return EXACT_MAP[category]
    for pattern, label in RULES:
        if re.search(pattern, category):
            return label
    return "other"
