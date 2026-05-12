"""
Module containing utility functions for preprocessing data, 
such as one-hot encoding and normalization.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, OneHotEncoder
from typeguard import typechecked

@typechecked
def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    x = df.iloc[:, :-1].copy()
    y = df.iloc[:, -1].copy()
    le_y = LabelEncoder()
    le_y.fit(y)
    y = pd.Series(le_y.transform(y), index=df.index, name=df.columns[-1])

    return x, y

@typechecked
def split_data(
        x: pd.DataFrame,
        y: pd.Series,
        train_index: np.ndarray,
        test_index: np.ndarray
        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x_train = x.iloc[train_index].copy()
    x_test = x.iloc[test_index].copy()
    for col in x_train.columns:
        if x_train[col].dtype == "object":
            le_x = LabelEncoder()
            le_x.fit(x_train[col])
            x_train[col] = pd.Series(le_x.transform(x_train[col]), index=x_train.index, name=col)
            x_test[col] = pd.Series(
                x_test[col].map(lambda v: le_x.transform([v])[0] if v in le_x.classes_ else -1),
                index=x_test.index,
                name=col
            )
    y_train = y.iloc[train_index]
    y_test  = y.iloc[test_index]

    return x_train, x_test, y_train, y_test

@typechecked
def one_hot_encode(
        df: pd.DataFrame,
        categorical_columns: list[str],
        encoder: OneHotEncoder | None = None
    ) -> tuple[pd.DataFrame, list[str], OneHotEncoder]:

    df = df.copy()
    nan_masks = {col: df[col].isna() for col in categorical_columns}

    df_filled = df.copy()
    for col in categorical_columns:
        df_filled[col] = df_filled[col].apply(
                lambda x: '__MISSING__' if pd.isna(x) \
                    else str(int(x)) if isinstance(x, float) else str(x)
            )

    if encoder is None:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop=None)
        encoder.fit(df_filled[categorical_columns])

    encoded_array = encoder.transform(df_filled[categorical_columns])
    encoded_col_names = encoder.get_feature_names_out(categorical_columns).tolist()

    df_encoded_cats = pd.DataFrame(encoded_array, columns=encoded_col_names, index=df.index)

    # Drop sentinel columns — these are artifacts, missingness is restored below
    df_encoded_cats = df_encoded_cats.drop(
        columns=[c for c in encoded_col_names if c.endswith('__MISSING__')],
        errors='ignore'
    )
    encoded_col_names = df_encoded_cats.columns.tolist()

    # Restore NaN for originally missing rows
    for col in categorical_columns:
        derived_cols = [c for c in encoded_col_names if c.startswith(col + '_')]
        df_encoded_cats.loc[nan_masks[col], derived_cols] = np.nan

    df_numeric = df.drop(columns=categorical_columns)
    df_result = pd.concat([df_numeric, df_encoded_cats], axis=1)

    return df_result, encoded_col_names, encoder

@typechecked
def normalize(
    x_train: pd.DataFrame,
    numeric_features: list[str]
    ) -> tuple[pd.DataFrame, MinMaxScaler]:
    """
    Normalize the test and train data using MinMaxScaler,
    fitting the scaler only on the training data to prevent data leakage.
    
    :param x_train: Dataframe containing the training data to be normalized
    :type x_train: pd.DataFrame
    :param x_test: Dataframe containing the test data to be normalized
    :type x_test: pd.DataFrame
    :return: Dataframes containing the normalized training and test data
    :rtype: tuple[pd.DataFrame, pd.DataFrame]
    """
    x_train_numeric = x_train.copy()[numeric_features]
    scaler = MinMaxScaler()
    scaler.fit(x_train_numeric)
    x_train_numeric_scaled = pd.DataFrame(
        scaler.transform(x_train_numeric),
        columns=x_train_numeric.columns,
        index=x_train_numeric.index
    )
    x_train_scaled = pd.concat(
        [x_train.drop(columns=numeric_features), x_train_numeric_scaled],
        axis=1
    )
    return x_train_scaled, scaler

@typechecked
def apply_types(x: pd.DataFrame, types: dict) -> pd.DataFrame:
    """
    Apply the original data types from the original DataFrame to the given DataFrame.
    
    :param x: Dataframe with current data
    :type x: pd.DataFrame
    :param x_original: Original Dataframe
    :type x_original: pd.DataFrame
    :return: Dataframe with current data with original data types applied
    :rtype: DataFrame
    """

    x_copy = x.copy()

    for col, dtype in types.items():
        if col not in x_copy.columns:
            raise ValueError(f"Column '{col}' not found in the DataFrame.")

        series = x_copy[col]

        if isinstance(dtype, pd.Int64Dtype) or pd.api.types.is_integer_dtype(dtype) or \
             isinstance(dtype, pd.BooleanDtype) or str(dtype) == "boolean":
            x_copy[col] = pd.to_numeric(series, errors="raise").round().astype(dtype)
        elif pd.api.types.is_integer_dtype(dtype):
            x_copy[col] = pd.to_numeric(series, errors="raise").round().astype(dtype)
        elif pd.api.types.is_float_dtype(dtype):
            x_copy[col] = pd.to_numeric(series, errors="raise").astype(dtype)
        else:
            x_copy[col] = series.astype(dtype)

    return x_copy

@typechecked
def reverse_one_hot_encode(
        df: pd.DataFrame,
        encoder: OneHotEncoder,
        original_columns: list[str]
    ) -> pd.DataFrame:
    if not original_columns:
        return df

    df = df.copy()
    full_encoded_cols = encoder.get_feature_names_out(original_columns).tolist()
    missing_sentinel_cols = [c for c in full_encoded_cols if c not in df.columns]

    for col in missing_sentinel_cols:
        df[col] = 0.0

    encoded_data = df[full_encoded_cols].to_numpy()
    decoded = encoder.inverse_transform(encoded_data)

    df = df.drop(columns=full_encoded_cols)
    for i, col in enumerate(original_columns):
        df[col] = decoded[:, i]

    return df

@typechecked
def denormalize(
        df: pd.DataFrame,
        scaler: MinMaxScaler,
        numerical_features: list[str]
    ) -> pd.DataFrame:
    df = df.copy()
    df[numerical_features] = scaler.inverse_transform(df[numerical_features])
    return df
