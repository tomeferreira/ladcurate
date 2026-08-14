import sys
import pathlib
import pytest
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.llm.search_patterns import search_patterns_in_dataset, get_not_detected_patterns

###############################
#    Search Patterns tests    #
###############################

@pytest.fixture(scope="module")
def sample_dataset() -> pd.DataFrame:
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
            "features": {"color": "red", "label": 0},
            "description": "red_users",
            "occurrence": "FREQUENT",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)

    entry = info[0]
    assert entry["count"] == 1
    assert entry["percentage"] == pytest.approx(1 / len(sample_dataset) * 100)
    assert entry["features"] == {"color": "red", "label": 0}
    assert isinstance(entry["matching_rows"], list)
    assert len(entry["matching_rows"]) == 1


def test_search_range_feature(sample_dataset):
    patterns = [
        {
            "features": {"age": {"min": 30, "max": 50}, "label": 1},
            "description": "age_30_50_label1",
            "occurrence": "FREQUENT",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)
    entry = info[0]
    assert entry["count"] == 3


def test_search_list_feature(sample_dataset):
    patterns = [
        {
            "features": {"color": ["green", "blue"], "label": 1},
            "description": "green_or_blue_label1",
            "occurrence": "FREQUENT",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)
    entry = info[0]
    assert entry["count"] == 3


def test_search_no_matches_returns_zero(sample_dataset):
    patterns = [
        {
            "features": {"age": {"min": 100, "max": 200}, "label": 1},
            "description": "no_age_matches",
            "occurrence": "FREQUENT",
        }
    ]

    info = search_patterns_in_dataset(patterns, sample_dataset)
    entry = info[0]
    assert entry["count"] == 0
    assert entry["percentage"] == 0
    assert entry["matching_rows"] == []


######################################
#  Get Not Detected Patterns tests   #
######################################

def test_get_not_detected_patterns():

    dataset = pd.read_csv("datasets_validation_patterns/titanic.csv")

    pattern = {
            "description":"female_survived",
			"features":{
				"Survived":1,
				"Sex":"female"
			},
			"occurrence":"FREQUENT"
		}

    not_detected_patterns = get_not_detected_patterns(pattern, dataset)

    assert isinstance(not_detected_patterns, list)
    assert len(not_detected_patterns) > 0

    for entry in not_detected_patterns:
        assert entry["count"] > 0
        assert entry["percentage"] > 0
        assert isinstance(entry["matching_rows"], list)
