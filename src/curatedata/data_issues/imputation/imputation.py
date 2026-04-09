"""
Module for handling missing data imputation.
"""

import pandas as pd
from typeguard import typechecked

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
            imputer.fit(x_train)
            x_train_imputed = pd.DataFrame(
                imputer.transform(x_train.copy()),
                columns=x_train.columns,
                index=x_train.index
            )
            x_test_imputed = pd.DataFrame(
                imputer.transform(x_test.copy()),
                columns=x_test.columns,
                index=x_test.index
            )
            if name == "GAIN":
                imputer.cleanup()

            data[name] = (x_train_imputed, x_test_imputed, y_train, y_test)
        else:
            x_train_deleted = x_train.copy().dropna()
            y_train_deleted = y_train.loc[x_train_deleted.index]
            x_test_deleted = x_test.copy().dropna()
            y_test_deleted = y_test.loc[x_test_deleted.index]
            data[name] = (x_train_deleted, x_test_deleted, y_train_deleted, y_test_deleted)

    return data
