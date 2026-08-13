import sys
import pathlib
import pytest
import pandas as pd
import numpy as np
import pandas.testing as pdt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.utils.preprocessing import (normalize, one_hot_encode, apply_types, preprocess_data,
											reverse_one_hot_encode, denormalize, split_data)

##########################
#    Preprocess tests    #
##########################

def test_preprocess():
    df = pd.DataFrame({
        "feature1": [1.0, 2.0, 3.0],
        "feature2": ["a", "b", "c"],
        "target": ["yes", "no", "yes"]
    })

    x, y = preprocess_data(df)

    assert x.shape == (3, 2)
    assert y.shape == (3,)
    assert set(x.columns) == {"feature1", "feature2"}
    assert x["feature1"].dtype == float
    assert x["feature2"].dtype == object
    assert y.dtype == int

#########################
#   Split data tests    #
#########################

def test_split_data():
    df = pd.DataFrame({
        "feature1": [1.0, 2.0, 3.0, 4.0],
        "feature2": ["a", "b", "c", "d"],
        "target": ["yes", "no", "yes", "no"]
    })

    x, y = preprocess_data(df)

    train_index = np.array([0, 1])
    test_index = np.array([2, 3])

    x_train, x_test, y_train, y_test = split_data(x, y, train_index, test_index)

    assert x_train.shape == (2, 2)
    assert x_test.shape == (2, 2)
    assert y_train.shape == (2,)
    assert y_test.shape == (2,)

################################
#    One Hot Encoding tests    #
################################

def test_one_hot_encode():
    df = pd.DataFrame({
        "color": ["red", "blue", "green"],
        "shape": ["circle", "square", "triangle"]
    })

    result, encoded_columns, _ = one_hot_encode(df, categorical_columns=["color", "shape"])

    expected_columns = {"color_red", "color_blue", "color_green",
                         "shape_circle", "shape_square", "shape_triangle"}
    assert set(encoded_columns) == expected_columns
    assert result.shape == (3, 6)
    assert result.loc[0, "color_red"] == 1
    assert result.loc[0, "color_blue"] == 0
    assert result.loc[0, "color_green"] == 0
    assert result.loc[0, "shape_circle"] == 1
    assert result.loc[0, "shape_square"] == 0
    assert result.loc[0, "shape_triangle"] == 0

def test_reverse_one_hot_encode():
    df = pd.DataFrame({
        "color": ["red", "blue", "green"],
        "shape": ["circle", "square", "triangle"]
    })

    result, _, encoder = one_hot_encode(df, categorical_columns=["color", "shape"])

    # Reverse the one-hot encoding
    df_reversed = reverse_one_hot_encode(result, encoder, ["color", "shape"])

    assert df_reversed.shape == df.shape
    assert set(df_reversed.columns) == set(df.columns)
    pdt.assert_frame_equal(df_reversed, df)

#########################
#    Normalize tests    #
#########################

def test_normalize_normal_dataframe():
    x_train = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    x_test = pd.DataFrame({
        "feature1": [3, 4],
        "feature2": [40, 50]
    })

    x_train_scaled, scaler = normalize(x_train, numeric_features=["feature1", "feature2"])
    x_test_scaled = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns)

    expected_x_train_scaled = pd.DataFrame({
        "feature1": [0.0, 0.25, 0.5, 0.75, 1.0],
        "feature2": [0.0, 0.25, 0.5, 0.75, 1.0]
    })

    expected_x_test_scaled = pd.DataFrame({
        "feature1": [0.5, 0.75],
        "feature2": [0.75, 1.0]
    })

    pdt.assert_frame_equal(x_train_scaled, expected_x_train_scaled)
    pdt.assert_frame_equal(x_test_scaled, expected_x_test_scaled)

def test_denormalize():
    x_train = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    x_train_scaled, scaler = normalize(x_train, numeric_features=["feature1", "feature2"])

    # Denormalize the scaled data
    x_train_denormalized = denormalize(x_train_scaled, scaler, numerical_features=["feature1", "feature2"])

    x_train_denormalized_corrected = apply_types(x_train_denormalized, {"feature1": "int64", "feature2": "int64"})

    pdt.assert_frame_equal(x_train_denormalized_corrected, x_train)

##########################
#    Apply type tests    #
##########################

def test_apply_types():
    df = pd.DataFrame({
        "feature1": [1.0, 2.0, 3.0],
        "feature2": ["a", "b", "c"],
        "feature3": [0.0, 1.0, 0.0],
        "feature4": [1, 2, 3]
    })

    types = {"feature1": "Int64", "feature2": "object", "feature3": "boolean", "feature4": "Float64"}

    result = apply_types(df, types)

    assert result["feature1"].dtype == "Int64"
    assert result["feature2"].dtype == "object"
    assert result["feature3"].dtype == "boolean"
    assert result["feature4"].dtype == "Float64"

def test_apply_types_with_missing_column():
    df = pd.DataFrame({
        "feature1": [1.0, 2.0, 3.0],
        "feature2": ["a", "b", "c"]
    })

    types = {"feature3": "boolean"}

    with pytest.raises(ValueError, match="Column 'feature3' not found in the DataFrame."):
        _ = apply_types(df, types)
