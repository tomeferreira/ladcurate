"""
Module for generating missing data in a dataset
using different missingness mechanisms (MCAR, MAR, MNAR).
"""

import pandas as pd
import numpy as np
from typeguard import typechecked

from mdatagen.multivariate.mMCAR import mMCAR
from mdatagen.univariate.uMAR import uMAR
from mdatagen.multivariate.mMNAR import mMNAR
from mdatagen.utils.feature_choice import FeatureChoice

@typechecked
def multivariate_md_generation(
        x: pd.DataFrame,
        y: pd.Series,
        method: str = "MCAR",
        missing_rate: float = 20,
        column_pairs: list | None = None
    ) -> tuple[pd.DataFrame, list | None]:
    """
    Introduce missing values into data using the specified missingness mechanism
    and missing rate in multiple features.
    
    Args:
        x (pd.DataFrame): DataFrame containing the data to be introduced with missing values.
        y (pd.Series): Target variable corresponding to the data in x.
        method (str): Missingness mechanism to apply ("MCAR", "MAR", or "MNAR").
        missing_rate (float): Percentage of missing values to introduce (between 0 and 100).
        column_pairs (list | None): Optional list of tuples specifying (x_miss, x_obs) pairs \
            for MAR mechanism.
    Returns:
        tuple[pd.DataFrame, list | None]: A tuple containing the DataFrame with missing values \
            and the actual column pairs used for MAR mechanism (if applicable).
    """

    if method not in ["MCAR", "MAR", "MNAR"]:
        raise ValueError(
            f"Invalid method: {method}. Supported methods are 'MCAR', 'MAR', and 'MNAR'."
        )
    if missing_rate < 0 or missing_rate > 100:
        raise ValueError(
            f"Invalid missing_rate: {missing_rate}. Missing rate must in [0, 100]."
        )

    label_mappings = {}
    for col in x.select_dtypes(include=["object", "category", "string"]).columns:
        codes, uniques = pd.factorize(x[col])
        label_mappings[col] = dict(enumerate(uniques))
        x[col] = codes

    x_to_add_miss = x.copy().astype(float)

    actual_pairs = None

    if method == "MCAR":
        generator = mMCAR(X=x_to_add_miss,
                    y=np.array(y),
                    missing_rate=missing_rate)

        x_missing = generator.random()

    elif method == "MAR":
        if column_pairs is not None:
            actual_pairs = column_pairs
            for col_xmiss, col_xobs in column_pairs:
                cols_to_check = col_xmiss if isinstance(col_xmiss, list) else [col_xmiss]
                for col in cols_to_check:
                    if col not in x_to_add_miss.columns or col_xobs not in x_to_add_miss.columns:
                        raise ValueError(
                            f"Invalid column pair: ({col}, {col_xobs}). Both columns must be in x."
                        )
        else:
            pairs, correlation_matrix = FeatureChoice._make_pairs(x_to_add_miss, y)
            actual_pairs = []
            for pair in pairs:
                if len(pair) % 2 == 0:
                    x_miss = FeatureChoice._find_most_correlated_feature_even(
                        correlation_matrix, pair
                    )
                    x_obs = next(elem for elem in pair if elem != x_miss)
                else:
                    x_miss = FeatureChoice._find_most_correlated_feature_odd(
                        correlation_matrix, pair
                    )
                    x_obs = set(pair).difference(x_miss).pop()
                actual_pairs.append((x_miss, x_obs))
        x_missing = x_to_add_miss.copy()
        for pair in actual_pairs:
            x_miss, x_obs = pair
            cols = x_miss if isinstance(x_miss, list) else [x_miss]
            for col in cols:
                generator = uMAR(
                    X=x_missing,
                    y=np.array(y),
                    missing_rate=missing_rate,
                    x_miss=col,
                    x_obs=x_obs,
                )
                x_missing = generator.lowest()
    else:
        generator = mMNAR(X=x_to_add_miss,
                    y=np.array(y),
                    n_xmiss=x_to_add_miss.shape[1],
                    threshold = 0)

        x_missing = generator.random(missing_rate=missing_rate, deterministic=True)

    try:
        x_missing.drop(columns=["target"], inplace=True)
    except Exception:
        pass

    x_missing.index = x.index
    for col, mapping in label_mappings.items():
        x_missing[col] = x_missing[col].round().astype("Int64").map(mapping)

    for col in x.columns:
        if pd.api.types.is_integer_dtype(x[col].dtype):
            x_missing[col] = pd.to_numeric(x_missing[col], errors="raise").round().astype("Int64")

    return x_missing, actual_pairs
