"""
Module containing utility functions for preprocessing data, inlcuding:
- splitting data into training and testing sets;
- one-hot encoding categorical features;
- normalizing numerical features;
- applying original data types to a DataFrame;
- reversing one-hot encoding;
- denormalizing numerical features.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, OneHotEncoder
from typeguard import typechecked

@typechecked
def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Preprocesses a dataframe by separating features and target variable,
     and encoding the target variable using LabelEncoder.
    
    Args:
        df (pd.DataFrame): The input dataframe to preprocess. \
        The last column is assumed to be the target variable.
    Returns:
        tuple[pd.DataFrame, pd.Series]: A tuple containing the features dataframe and the encoded \
        target variable series.
    """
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
    """
    Splits the features and target variable into training and testing sets \
    based on the provided indices.

    Args:
        x (pd.DataFrame): The features dataframe.
        y (pd.Series): The target variable series.
        train_index (np.ndarray): Indices for the training set.
        test_index (np.ndarray): Indices for the testing set.
    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]: A tuple containing \
            the training features (x_train), testing features (x_test), \
            training target variable (y_train), and testing target variable (y_test).
    """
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
    """
    Encodes categorical features in the dataframe using one-hot encoding, 
    while preserving NaN values.

    Args:
        df (pd.DataFrame): The input dataframe containing categorical features.
        categorical_columns (list[str]): List of column names to be one-hot encoded.
        encoder (OneHotEncoder | None): An optional pre-fitted OneHotEncoder. \
            If None, a new encoder will be created and fitted on the data.
    Returns:
        tuple[pd.DataFrame, list[str], OneHotEncoder]: A tuple containing the dataframe \
            with one-hot encoded categorical features, a list of the new column names, \
            and the fitted OneHotEncoder.
    """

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

    # Drop sentinel columns - these are artifacts, missingness is restored below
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
    data: pd.DataFrame,
    numeric_features: list[str]
    ) -> tuple[pd.DataFrame, MinMaxScaler]:
    """
    Normalize the data using MinMaxScaler.
    
    Args:
        data (pd.DataFrame): Dataframe containing the data to be normalized.
    Returns:
        tuple[pd.DataFrame, MinMaxScaler]: A tuple containing the normalized dataframe \
            and the fitted MinMaxScaler.
    """
    data_numeric = data.copy()[numeric_features]
    scaler = MinMaxScaler()
    scaler.fit(data_numeric)
    data_numeric_scaled = pd.DataFrame(
        scaler.transform(data_numeric),
        columns=data_numeric.columns,
        index=data_numeric.index
    )
    data_scaled = pd.concat(
        [data.drop(columns=numeric_features), data_numeric_scaled],
        axis=1
    )
    return data_scaled, scaler

@typechecked
def apply_types(x: pd.DataFrame, types: dict) -> pd.DataFrame:
    """
    Apply the original data types from the original DataFrame to the given DataFrame.
    
    Args:
        x (pd.DataFrame): Dataframe with current data.
        types (dict): Dictionary mapping column names to their original data types.
    Returns:
        pd.DataFrame: Dataframe with current data with original data types applied.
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
    """
    Reverses one-hot encoding.

    Args:
        df (pd.DataFrame): Dataframe with one-hot encoded features.
        encoder (OneHotEncoder): The fitted OneHotEncoder used for encoding.
        original_columns (list[str]): List of original column names before encoding.
    Returns:
        pd.DataFrame: Dataframe with one-hot encoded features reversed back to original \
            categorical features.
    """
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
    """
    Denormalizes the numerical features in the dataframe using the provided MinMaxScaler.    
    """
    df = df.copy()
    df[numerical_features] = scaler.inverse_transform(df[numerical_features])
    return df
