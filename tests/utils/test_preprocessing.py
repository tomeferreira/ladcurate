import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

import pandas as pd
import pandas.testing as pdt

from curatedata.utils.preprocessing import apply_original_types, normalize, one_hot_encode

################################
#    One Hot Encoding tests    #
################################

def test_one_hot_encode():
    df = pd.DataFrame({
        "color": ["red", "blue", "green"],
        "shape": ["circle", "square", "triangle"]
    })

    result = one_hot_encode(df)

    expected_columns = {"color_red", "color_blue", "color_green",
                         "shape_circle", "shape_square", "shape_triangle"}
    assert set(result.columns) == expected_columns
    assert result.shape == (3, 6)
    assert result.loc[0, "color_red"] == 1
    assert result.loc[0, "color_blue"] == 0
    assert result.loc[0, "color_green"] == 0
    assert result.loc[0, "shape_circle"] == 1
    assert result.loc[0, "shape_square"] == 0
    assert result.loc[0, "shape_triangle"] == 0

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

    x_train_scaled, x_test_scaled = normalize(x_train, x_test)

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

def test_normalize_with_none_test():
    x_train = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    x_test = None

    x_train_scaled, x_test_scaled = normalize(x_train, x_test)

    expected_x_train_scaled = pd.DataFrame({
        "feature1": [0.0, 0.25, 0.5, 0.75, 1.0],
        "feature2": [0.0, 0.25, 0.5, 0.75, 1.0]
    })

    pdt.assert_frame_equal(x_train_scaled, expected_x_train_scaled)
    assert x_test_scaled is None

####################################
#    Apply original types tests    #
####################################

def test_apply_original_types_preserves_dtypes_and_rounds_ints():
    x_original = pd.DataFrame(
        {
            "a": pd.Series([1, 2, 3], dtype="int64"),
            "b": pd.Series([1.1, 2.2, 3.3], dtype="float64"),
            "c": pd.Series(["x", "y", "z"], dtype="object"),
        }
    )

    x = pd.DataFrame(
        {
            "a": [1.0, 2.9, 3.4],
            "b": [1.5, 2.5, 3.5],
            "c": ["x", "y", "z"],
        }
    )

    result = apply_original_types(x, x_original)

    expected_a = pd.Series([1, 3, 3], dtype="Int64", name="a")
    expected_b = pd.Series([1.5, 2.5, 3.5], dtype="float64", name="b")
    expected_c = pd.Series(["x", "y", "z"], dtype="object", name="c")

    pdt.assert_series_equal(result["a"], expected_a)
    pdt.assert_series_equal(result["b"], expected_b)
    pdt.assert_series_equal(result["c"], expected_c)


def test_apply_original_types_handles_nullable_ints_and_nans():
    x_original = pd.DataFrame({"a": pd.Series([1, pd.NA, 3], dtype="Int64")})

    x = pd.DataFrame({"a": [1.2, float("nan"), 2.7]})

    result = apply_original_types(x, x_original)

    assert str(result["a"].dtype) == "Int64"

    assert result.loc[0, "a"] == 1
    assert pd.isna(result.loc[1, "a"])
    assert result.loc[2, "a"] == 3
