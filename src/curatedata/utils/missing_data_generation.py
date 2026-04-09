"""
Module for generating missing data in a dataset
using different missingness mechanisms (MCAR, MAR, MNAR).
"""

import pandas as pd
import numpy as np
import os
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
    
    :param x: DataFrame containing the data to be introduced with missing values
    :type x: pd.DataFrame
    :param y: Target variable corresponding to the data in x
    :type y: pd.Series
    :param method: Missingness mechanism to apply ("MCAR", "MAR", or "MNAR")
    :type method: str
    :param missing_rate: Percentage of missing values to introduce (between 0 and 100)
    :type missing_rate: float
    :param column_pairs: Optional list of tuples specifying (x_miss, x_obs) pairs for MAR mechanism
    :type column_pairs: list | None
    :return: X data with missing values
    :rtype: pd.DataFrame
    """

    if method not in ["MCAR", "MAR", "MNAR"]:
        raise ValueError(
            f"Invalid method: {method}. Supported methods are 'MCAR', 'MAR', and 'MNAR'."
        )
    if missing_rate < 0 or missing_rate > 100:
        raise ValueError(
            f"Invalid missing_rate: {missing_rate}. Missing rate must in [0, 100]."
        )

    x = x.astype(float)

    actual_pairs = None

    if method == "MCAR":
        generator = mMCAR(X=x,
                    y=np.array(y),
                    missing_rate=missing_rate)

        x_missing = generator.random()

    elif method == "MAR":
        if column_pairs is not None:
            actual_pairs = column_pairs
            for col_xmiss, col_xobs in column_pairs:
                cols_to_check = col_xmiss if isinstance(col_xmiss, list) else [col_xmiss]
                for col in cols_to_check:
                    if col not in x.columns or col_xobs not in x.columns:
                        raise ValueError(
                            f"Invalid column pair: ({col}, {col_xobs}). Both columns must be in x."
                        )
        else:
            pairs, correlation_matrix = FeatureChoice._make_pairs(x, y)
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
        x_missing = x.copy()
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
        generator = mMNAR(X=x,
                    y=np.array(y),
                    n_xmiss=x.shape[1],
                    threshold = 0)

        x_missing = generator.random(missing_rate=missing_rate, deterministic=True)

    try:
        x_missing.drop(columns=["target"], inplace=True)
    except Exception:
        pass

    x_missing.index = x.index

    return x_missing, actual_pairs
