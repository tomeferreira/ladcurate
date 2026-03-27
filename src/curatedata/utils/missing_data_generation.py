"""
Module for generating missing data in a dataset
using different missingness mechanisms (MCAR, MAR, MNAR).
"""

import pandas as pd
import numpy as np
from typeguard import typechecked

from mdatagen.multivariate.mMCAR import mMCAR
from mdatagen.multivariate.mMAR import mMAR
from mdatagen.multivariate.mMNAR import mMNAR

@typechecked
def multivariate_md_generation(
        x: pd.DataFrame,
        y: pd.Series,
        method: str = "MCAR",
        missing_rate: float = 20,
        n_xmiss: int = 2
    ) -> pd.DataFrame:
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
    :param n_xmiss: Number of features to have missing values (between 1 and nº of features in x). 
                    Only applicable for "MAR" and "MNAR" methods.
    :type n_xmiss: int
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
    if n_xmiss < 1 or n_xmiss > x.shape[1]:
        raise ValueError(
            f"Invalid n_xmiss: {n_xmiss}. Number of features to miss must in [1, nº features in x]."
        )

    x = x.astype(float)

    if method == "MCAR":
        generator = mMCAR(X=x,
                    y=np.array(y),
                    missing_rate=missing_rate)

        x_missing = generator.random()

    elif method == "MAR":
        generator = mMAR(X=x,
                    y=np.array(y),
                    n_xmiss=n_xmiss)

        x_missing = generator.correlated(missing_rate=missing_rate)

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

    return x_missing
