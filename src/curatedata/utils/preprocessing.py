"""
Module containing utility functions for preprocessing data, 
such as one-hot encoding and normalization.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from typeguard import typechecked

@typechecked
def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    x = df.iloc[:, :-1].copy()
    for col in x.columns:
        if x[col].dtype == "object":
            le_x = LabelEncoder()
            le_x.fit(x[col])
            x[col] = pd.Series(le_x.transform(x[col]), index=x.index, name=col)
    y = df.iloc[:, -1].copy()
    le_y = LabelEncoder()
    le_y.fit(y)
    y = pd.Series(le_y.transform(y), index=df.index, name=df.columns[-1])

    return x, y

@typechecked
def one_hot_encode(
        df: pd.DataFrame,
        categorical_columns: list[str]
    ) -> tuple[pd.DataFrame, list[str]]:
    """
    One-hot encode the given DataFrame, ensuring that the resulting columns match those of the
    original DataFrame's one-hot encoding, and that missing values are preserved as NA.

    :param df: DataFrame to be one-hot encoded
    :type df: pd.DataFrame
    
    """
    df = df.copy()
    encoded_parts = []
    encoded_columns = []
    nan_masks = {}
    for col in categorical_columns:
        nan_masks[col] = df[col].isna()

        dummies = pd.get_dummies(df[col], prefix=col, drop_first=False).astype(np.float64)

        dummies.loc[nan_masks[col]] = np.nan
        encoded_columns.extend(dummies.columns.tolist())
        encoded_parts.append(dummies)

    df = df.drop(columns=categorical_columns)
    df_encoded = pd.concat([df] + encoded_parts, axis=1)
    return df_encoded, encoded_columns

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
    x_train_numeric_scaled = pd.DataFrame(scaler.transform(x_train_numeric),
                                          columns=x_train_numeric.columns)
    x_train_scaled = pd.concat([x_train.drop(columns=numeric_features), x_train_numeric_scaled], axis=1)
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
        elif pd.api.types.is_float_dtype(dtype):
            x_copy[col] = pd.to_numeric(series, errors="raise").astype(dtype)
        else:
            x_copy[col] = series.astype(dtype)

    return x_copy
