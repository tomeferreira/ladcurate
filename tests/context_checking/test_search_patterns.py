import sys
import pathlib
import pytest
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.context_checking.search_patterns import search_patterns_in_dataset

###############################
#    Search Patterns tests    #
###############################

@pytest.fixture(scope="module")
def sample_dataset() -> pd.DataFrame:
    # columns order matters: last column is assumed to be the label
    data = {
        "age": [25, 30, 40, 35, 60, 55],
        "color": ["red", "blue", "green", "red", "blue", "green"],
        "score": [0.1, 0.8, 0.5, 0.9, 0.2, 0.7],
        "label": [0, 1, 1, 1, 0, 1],
    }
    df = pd.DataFrame(data)[["age", "color", "score", "label"]]
    return df


def test_search_exact_match(sample_dataset):
    patterns = [
        {
            "features": {"color": "red"},
            "label": 0,
            "description": "red_users",
            "occurrence": "COMMON",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)

    assert "red_users" in info
    entry = info["red_users"]
    # there are two rows with color red, but only one has label 0
    assert entry["count_not_label"] == 2
    assert entry["count"] == 1
    assert entry["percentage"] == pytest.approx(1 / len(sample_dataset) * 100)
    assert entry["accuracy"] == pytest.approx(50.0)
    assert entry["features"] == {"color": "red"}
    assert isinstance(entry["matching_rows"], list)
    assert len(entry["matching_rows"]) == 1


def test_search_range_feature(sample_dataset):
    patterns = [
        {
            "features": {"age": {"min": 30, "max": 50}},
            "label": 1,
            "description": "age_30_50_label1",
            "occurrence": "COMMON",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)
    entry = info["age_30_50_label1"]
    # ages 30,40,35 => three rows, all labeled 1
    assert entry["count_not_label"] == 3
    assert entry["count"] == 3
    assert entry["accuracy"] == pytest.approx(100.0)


def test_search_list_feature(sample_dataset):
    patterns = [
        {
            "features": {"color": ["green", "blue"]},
            "label": 1,
            "description": "green_or_blue_label1",
            "occurrence": "COMMON",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)
    entry = info["green_or_blue_label1"]
    # colors green/blue appear 4 times; of these, three have label 1
    assert entry["count_not_label"] == 4
    assert entry["count"] == 3
    assert entry["accuracy"] == pytest.approx(75.0)


def test_search_no_matches_returns_zero(sample_dataset):
    patterns = [
        {
            "features": {"age": {"min": 100, "max": 200}},
            "label": 1,
            "description": "no_age_matches",
            "occurrence": "COMMON",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)
    entry = info["no_age_matches"]
    assert entry["count_not_label"] == 0
    assert entry["count"] == 0
    assert entry["percentage"] == 0
    assert entry["accuracy"] == 0
    assert entry["matching_rows"] == []

def test_search_pattern_without_label(sample_dataset):
    patterns = [
        {
            "features": {"color": "red"},
            "label": None,
            "description": "red_users_no_label",
            "occurrence": "COMMON",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)
    entry = info["red_users_no_label"]
    assert entry["count_not_label"] == "N/A"
    assert entry["accuracy"] == "N/A"