import pytest

from job_resume_matching.categories import normalize_category
from job_resume_matching.config import EXACT_MAP

# Every raw category found in the resume dataset this project was built with, and the bucket the notebook's
# normalize_category produced for it. This is a regression test for the refactor, not an independent check.
OBSERVED = {
    "accountant": "finance",
    "advocate": "legal",
    "agriculture": "agriculture",
    "apparel": "retail",
    "architecture": "engineering",
    "arts": "design",
    "automobile": "engineering",
    "aviation": "engineering",
    "banking": "banking",
    "blockchain": "information technology",
    "bpo": "operations",
    "building and construction": "engineering",
    "business analyst": "business analyst",
    "civil engineer": "engineering",
    "consultant": "consulting",
    "data science": "data science",
    "database": "information technology",
    "designing": "design",
    "devops": "information technology",
    "digital media": "digital media",
    "dotnet developer": "information technology",
    "education": "education",
    "electrical engineering": "engineering",
    "etl developer": "information technology",
    "finance": "finance",
    "food and beverages": "hospitality",
    "health and fitness": "healthcare",
    "human resources": "hr",
    "information technology": "information technology",
    "java developer": "information technology",
    "management": "management",
    "mechanical engineer": "engineering",
    "network security engineer": "information technology",
    "operations manager": "management",
    "pmo": "business analyst",
    "public relations": "marketing",
    "python developer": "information technology",
    "react developer": "information technology",
    "sales": "sales",
    "sap developer": "information technology",
    "sql developer": "information technology",
    "testing": "information technology",
    "web designing": "design",
}


def test_observed_list_covers_43_categories():
    assert len(OBSERVED) == 43


@pytest.mark.parametrize(("raw", "expected"), sorted(OBSERVED.items()))
def test_observed_categories_map_as_in_the_notebook(raw, expected):
    assert normalize_category(raw) == expected


def test_only_a_few_observed_categories_rely_on_the_regex_rules():
    # Everything else is covered by the exact map; these four are resolved by RULES.
    assert set(OBSERVED) - set(EXACT_MAP) == {"sales", "agriculture", "health and fitness", "education"}


def test_input_is_trimmed_and_lowercased():
    assert normalize_category("  SALES ") == "sales"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("cloud architect", "information technology"), ("tax advisor", "finance"), ("legal counsel", "legal")],
)
def test_keyword_rules_handle_unseen_categories(raw, expected):
    assert normalize_category(raw) == expected


def test_unknown_and_missing_values_become_other():
    assert normalize_category("zzz") == "other"
    assert normalize_category(None) == "other"


def test_known_limitation_short_rule_tokens_match_inside_longer_words():
    # The first rule contains "ai" without word boundaries, so "trainer" (meant for education) lands in IT.
    # This documents current behaviour; it is not a claim that the behaviour is right.
    assert normalize_category("trainer") == "information technology"
