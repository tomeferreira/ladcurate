"""
Module containing utility functions for preprocessing data, 
such as one-hot encoding and normalization.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from typeguard import typechecked

from ..profiling.statistics import get_categorical_features, get_numeric_features

@typechecked
def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    x = df.iloc[:, :-1]
    for col in x.columns:
        if x[col].dtype == "object":
            le_x = LabelEncoder()
            le_x.fit(x[col])
            x[col] = pd.Series(le_x.transform(x[col]), index=x.index, name=col)
    y = df.iloc[:, -1]
    le_y = LabelEncoder()
    le_y.fit(y)
    y = pd.Series(le_y.transform(y), index=df.index, name=df.columns[-1])

    return x, y

@typechecked
def one_hot_encode(df_to_transform: pd.DataFrame, original_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    One-hot encode the given DataFrame, ensuring that the resulting columns match those of the
    original DataFrame's one-hot encoding, and that missing values are preserved as NA.

    :param df_to_transform: DataFrame to be one-hot encoded
    :type df_to_transform: pd.DataFrame
    :param original_df: Original DataFrame used as reference for one-hot encoding
    :type original_df: pd.DataFrame
    :return: One-hot encoded DataFrame with columns matching the original DataFrame's
    one-hot encoding and missing values preserved as NA
    :rtype: pd.DataFrame
    """
    df_to_transform = df_to_transform.copy()
    columns = get_categorical_features(original_df)
    encoded_parts = []
    encoded_columns = []
    nan_masks = {}
    for col in columns:
        nan_masks[col] = df_to_transform[col].isna()

        # Get reference categories from original_df
        reference_dummies = pd.get_dummies(original_df[col], prefix=col, drop_first=False)

        dummies = pd.get_dummies(df_to_transform[col], prefix=col, drop_first=False).astype("Float64")
        dummies.columns = [c.replace(".0", "") for c in dummies.columns]
        dummies = dummies.reindex(columns=reference_dummies.columns, fill_value=0).astype("Float64")

        dummies.loc[nan_masks[col]] = np.nan
        encoded_columns.extend(dummies.columns.tolist())
        encoded_parts.append(dummies)

    df_to_transform = df_to_transform.drop(columns=columns)
    df_encoded = pd.concat([df_to_transform] + encoded_parts, axis=1)
    return df_encoded, encoded_columns

@typechecked
def normalize(
    x_train: pd.DataFrame
    ) -> tuple[pd.DataFrame, MinMaxScaler, list[str]]:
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
    numeric_features = get_numeric_features(x_train)
    x_train_numeric = x_train.copy()[numeric_features]
    scaler = MinMaxScaler()
    scaler.fit(x_train_numeric)
    x_train_numeric_scaled = pd.DataFrame(scaler.transform(x_train_numeric), columns=x_train_numeric.columns)
    x_train_scaled = pd.concat([x_train.drop(columns=numeric_features), x_train_numeric_scaled], axis=1)
    return x_train_scaled, scaler, numeric_features

@typechecked
def apply_types(x: pd.DataFrame, types) -> pd.DataFrame:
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

        if dtype == "boolean":
            x_copy[col] = x_copy[col].round().astype("boolean")
        if pd.api.types.is_integer_dtype(dtype):
            x_copy[col] = x_copy[col].round().astype("Int64")
        else:
            x_copy[col] = x_copy[col].astype(dtype)

    return x_copy
