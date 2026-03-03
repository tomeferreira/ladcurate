"""
Module for handling missing data imputation.
"""

import pandas as pd
from typeguard import typechecked

from ...utils.preprocessing import apply_original_types

@typechecked
def impute_missing_values(
        imputers: dict,
        x_train: pd.DataFrame,
        x_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series
    ) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
    """
    Docstring for impute_missing_values
    
    :param imputers: Dictionary containing the imputation methods to be applied,
                    where keys the imputation methods names and values are the imputer instances.
    :type imputers: dict
    :param x_train: Train data
    :type x_train: pd.DataFrame
    :param x_test: Test data
    :type x_test: pd.DataFrame
    :param y_train: Train target
    :type y_train: pd.Series
    :param y_test: Test target
    :type y_test: pd.Series
    :return: Dictionary containing the imputed datasets for each imputation method.
    :rtype: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
    """

    data = {}

    for name, imputer in imputers.items():
        if imputer is not None:
            if name != "GAIN":
                imputer.fit(x_train)
                x_train_imputed = pd.DataFrame(imputer.transform(x_train), columns=x_train.columns)
                x_test_imputed = pd.DataFrame(imputer.transform(x_test), columns=x_test.columns)
            else:
                x_train_imputed = pd.DataFrame(imputer.fit_transform(x_train), columns=x_train.columns)
                x_test_imputed = pd.DataFrame(imputer.fit_transform(x_test), columns=x_test.columns)

            x_train_imputed = apply_original_types(x_train_imputed, x_train)
            x_test_imputed = apply_original_types(x_test_imputed, x_test)

            data[name] = (x_train_imputed, x_test_imputed, y_train, y_test)
        else:
            x_train = x_train.dropna()
            y_train = y_train[x_train.index]
            x_test = x_test.dropna()
            y_test = y_test[x_test.index]
            data[name] = (x_train, x_test, y_train, y_test)

    return data
