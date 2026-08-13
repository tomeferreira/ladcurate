import sys
import pathlib
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.utils.helpers import (load_config, get_categorical_features, get_numeric_features,
									  sort_patterns_by_occurrence, get_correlation_alerts)

####################
# Load Config Test #
####################

def test_load_config():
    config = load_config()
    assert isinstance(config, dict)
    assert "paths" in config
    assert "prompts" in config["paths"]
    assert "schemas" in config["paths"]
    assert "logs" in config["paths"]

#############################
# Categorical Features Test #
#############################

def test_get_categorical_features():
    df = pd.DataFrame({
        "A": ["a", "b", "c"],
        "B": [1, 2, 3],
        "C": [True, False, True],
        "D": [1.0, 2.0, 3.0],
        "E": ["x", "y", "z"]
    })
    categorical = get_categorical_features(df, max_unique=2)
    assert set(categorical) == {"A", "C", "E"}

def test_get_categorical_features_with_dtype():
    df = pd.DataFrame({
        "A": ["a", "b", "c"],
        "B": [1, 2, 3],
        "C": [True, False, True],
        "D": [1.0, 2.0, 3.0],
        "E": ["x", "y", "z"]
    })
    dtype = {
        "A": {"type": "Categorical"},
        "B": {"type": "Continuous Integer"},
        "C": {"type": "Binary"},
        "D": {"type": "Continuous Real"},
        "E": {"type": "Categorical"}
    }
    categorical = get_categorical_features(df, dtype=dtype)
    assert set(categorical) == {"A", "C", "E"}

def test_get_categorical_features_with_dtype_missing_column():
    df = pd.DataFrame({
        "A": ["a", "b", "c"],
        "B": [1, 2, 3],
        "C": [True, False, True],
        "D": [1.0, 2.0, 3.0],
        "E": ["x", "y", "z"]
    })
    dtype = {
        "A": {"type": "Categorical"},
        "B": {"type": "Continuous Integer"},
        "C": {"type": "Binary"},
        "D": {"type": "Continuous Real"},
        "E": {"type": "Categorical"},
        "F": {"type": "Categorical"}  # F is not in the DataFrame
    }
    categorical = get_categorical_features(df, dtype=dtype)
    assert set(categorical) == {"A", "C", "E"}

#########################
# Numeric Features Test #
#########################

def test_get_numeric_features():
    df = pd.DataFrame({
        "A": ["a", "b", "c"],
        "B": [1, 2, 3],
        "C": [True, False, True],
        "D": [1.0, 2.0, 3.0],
        "E": ["x", "y", "z"]
    })
    numeric = get_numeric_features(df, max_unique=2)
    assert set(numeric) == {"B", "D"}

def test_get_numeric_features_with_dtype():
    df = pd.DataFrame({
        "A": ["a", "b", "c"],
        "B": [1, 2, 3],
        "C": [True, False, True],
        "D": [1.0, 2.0, 3.0],
        "E": ["x", "y", "z"]
    })
    dtype = {
        "A": {"type": "Categorical"},
        "B": {"type": "Continuous Integer"},
        "C": {"type": "Binary"},
        "D": {"type": "Continuous Real"},
        "E": {"type": "Categorical"}
    }
    numeric = get_numeric_features(df, dtype=dtype)
    assert set(numeric) == {"B", "D"}

####################################
# Sort Patterns by Occurrence Test #
####################################

def test_sort_patterns_by_occurrence():
    context_checking_results = [
        {"features": {"feature_1":"A"}, "occurrence": "INFREQUENT"},
        {"features": {"feature_1":"B"}, "occurrence": "FREQUENT"},
        {"features": {"feature_1":"C"}, "occurrence": "INFREQUENT"},
        {"features": {"feature_1":"D"}, "occurrence": "FREQUENT"}
    ]
    sorted_results = sort_patterns_by_occurrence(context_checking_results)
    assert sorted_results[0]["features"]["feature_1"] == "B"
    assert sorted_results[1]["features"]["feature_1"] == "D"
    assert sorted_results[2]["features"]["feature_1"] == "A"
    assert sorted_results[3]["features"]["feature_1"] == "C"

###########################
# Correlation Alerts Test #
###########################

def test_get_correlation_alerts():
    corr_df = pd.DataFrame({
        "A": [1.0, 0.6, 0.2],
        "B": [0.6, 1.0, 0.4],
        "C": [0.2, 0.4, 1.0]
    }, index=["A", "B", "C"])
    alerts = get_correlation_alerts(corr_df, threshold=0.5)
    assert len(alerts) == 1
    assert alerts[0]["feature_1"] == "A"
    assert alerts[0]["feature_2"] == "B"
    assert alerts[0]["correlation"] == 0.6