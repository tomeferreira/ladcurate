"""
Module containing utility functions for preprocessing data, 
such as one-hot encoding and normalization.
"""

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from typeguard import typechecked

from ..profiling.statistics import get_categorical_features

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
def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode the categorical features in the input DataFrame.
    
    :param df: Dataframe to be one-hot encoded
    :type df: pd.DataFrame
    :return: One-hot encoded DataFrame
    :rtype: DataFrame
    """

    df = df.copy()

    columns = get_categorical_features(df)

    encoded_parts = []
    nan_masks = {}

    for col in columns:
        nan_masks[col] = df[col].isna()
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)

        dummies.loc[nan_masks[col]] = pd.NA

        encoded_parts.append(dummies)

    df = df.drop(columns=columns)
    df_encoded = pd.concat([df] + encoded_parts, axis=1)

    return df_encoded

@typechecked
def normalize(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame | None
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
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
    scaler = MinMaxScaler()
    scaler.fit(x_train)
    x_train_scaled = pd.DataFrame(scaler.transform(x_train), columns=x_train.columns)
    if x_test is not None:
        x_test_scaled = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns)
    else:
        x_test_scaled = None
    return x_train_scaled, x_test_scaled

@typechecked
def apply_original_types(x: pd.DataFrame, x_original: pd.DataFrame) -> pd.DataFrame:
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

    for col in x.columns:
        orig_dtype = x_original[col].dtype

        if pd.api.types.is_integer_dtype(orig_dtype):
            x_copy[col] = (
                x_copy[col]
                .round()
                .astype("Int64")
            )
        else:
            x_copy[col] = x_copy[col].astype(orig_dtype)

    return x_copy
