import sys
import pathlib
import pytest
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.utils.metrics import calculate_fidelity_metrics, calculate_privacy_metrics


##########################
# Fidelity Metrics Tests #
##########################

def test_calculate_fidelity_metrics():
    # Create sample dataframes
    df_train = pd.DataFrame({
        'num_col1': [1, 2, 3, 4, 5],
        'num_col2': [5, 4, 3, 2, 1],
        'cat_col1': ['A', 'B', 'A', 'B', 'A'],
        'cat_col2': ['X', 'Y', 'X', 'Y', 'X']
    })

    df_generated = pd.DataFrame({
        'num_col1': [1, 2, 3, 4, 5],
        'num_col2': [5, 4, 3, 2, 1],
        'cat_col1': ['A', 'B', 'A', 'B', 'A'],
        'cat_col2': ['X', 'Y', 'X', 'Y', 'X']
    })

    cols_dict = {
        'num_col1': {
            "type": "Continuous Integer"
        },
        "num_col2": {
            "type": "Continuous Integer"
        },
        "cat_col1": {
            "type": "Categorical",
            "categories": ["A", "B"]
        },
        "cat_col2": {
            "type": "Categorical",
            "categories": ["X", "Y"]
        }
    }

    metrics = calculate_fidelity_metrics(df_train, df_generated, categorical_cols=['cat_col1', 'cat_col2'], columns=cols_dict)

    # Check if metrics dictionary contains expected keys
    expected_keys = [
        "ks", "tv_complement", "correlation_similarity",
        "contingency_similarity", "range_coverage", "statistic_similarity"
    ]
    for key in expected_keys:
        assert key in metrics

#########################
# Privacy Metrics Tests #
#########################

def test_calculate_privacy_metrics():
    # Create sample dataframes
    df_train = pd.DataFrame({
        'num_col1': [1, 2, 3, 4, 5],
        'num_col2': [5, 4, 3, 2, 1],
        'cat_col1': ['A', 'B', 'A', 'B', 'A'],
        'cat_col2': ['X', 'Y', 'X', 'Y', 'X']
    })

    df_test = pd.DataFrame({
        'num_col1': [6, 7, 8, 9, 10],
        'num_col2': [10, 9, 8, 7, 6],
        'cat_col1': ['C', 'D', 'C', 'D', 'C'],
        'cat_col2': ['Z', 'W', 'Z', 'W', 'Z']
    })

    df_generated = pd.DataFrame({
        'num_col1': [1, 2, 3, 4, 5],
        'num_col2': [5, 4, 3, 2, 1],
        'cat_col1': ['A', 'B', 'A', 'B', 'A'],
        'cat_col2': ['X', 'Y', 'X', 'Y', 'X']
    })

    cols_dict = {
            'num_col1': {
                "type": "Continuous Integer"
            },
            "num_col2": {
                "type": "Continuous Integer"
            },
            "cat_col1": {
                "type": "Categorical",
                "categories": ["A", "B"]
            },
            "cat_col2": {
                "type": "Categorical",
                "categories": ["X", "Y"]
            }
        }

    metrics = calculate_privacy_metrics(df_train, df_test, df_generated, columns=cols_dict)

    # Check if metrics dictionary contains expected keys
    expected_keys = ["novelty_score", "nndr", "priv_loss_nndr", "priv_loss_nndr",
                     "dcr", "hit_rate", "eps_risk", "priv_loss_eps", "mia_recall",
                     "mia_precision", "mia_f1"]
    for key in expected_keys:
        assert key in metrics