import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

import pandas as pd

from curatedata.utils.missing_data_generation import multivariate_md_generation


####################################################
#    Multivariate Missing Data Generation tests    #
####################################################

def test_multivariate_md_generation_mcar():

    x = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    y = pd.Series([0, 0, 1, 1, 1])

    x_missing, y_missing = multivariate_md_generation(x, y, method="MCAR", missing_rate=40)

    assert x_missing.isna().sum().sum() > 0
    assert y_missing.isna().sum() == 0

def test_multivariate_md_generation_mar():

    x = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    y = pd.Series([0, 0, 1, 1, 1])

    x_missing, y_missing = multivariate_md_generation(x, y, method="MAR", missing_rate=40)

    assert x_missing.isna().sum().sum() > 0
    assert y_missing.isna().sum() == 0

def test_multivariate_md_generation_mnar():

    x = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    y = pd.Series([0, 0, 1, 1, 1])

    x_missing, y_missing = multivariate_md_generation(x, y, method="MNAR", missing_rate=40)

    assert x_missing.isna().sum().sum() > 0
    assert y_missing.isna().sum() == 0

def test_multivariate_md_generation_invalid_method():
    x = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    y = pd.Series([0, 0, 1, 1, 1])

    try:
        multivariate_md_generation(x, y, method="INVALID", missing_rate=40)
        assert False, "Expected ValueError for invalid method"
    except ValueError as e:
        assert str(e) == "Invalid method: INVALID. Supported methods are 'MCAR', 'MAR', and 'MNAR'."

def test_multivariate_md_generation_invalid_missing_rate():
    x = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    y = pd.Series([0, 0, 1, 1, 1])

    try:
        multivariate_md_generation(x, y, method="MCAR", missing_rate=150)
        assert False, "Expected ValueError for invalid missing rate"
    except ValueError as e:
        assert str(e) == "Invalid missing_rate: 150. Missing rate must in [0, 100]."

def test_multivariate_md_generation_invalid_n_xmiss():
    x = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    y = pd.Series([0, 0, 1, 1, 1])

    try:
        multivariate_md_generation(x, y, method="MAR", missing_rate=40, n_xmiss=5)
        assert False, "Expected ValueError for invalid n_xmiss"
    except ValueError as e:
        assert str(e) == "Invalid n_xmiss: 5. Number of features to miss must in [1, nº features in x]."
