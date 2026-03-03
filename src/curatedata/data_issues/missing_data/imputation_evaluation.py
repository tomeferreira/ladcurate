"""
Module for evaluating the quality of imputation methods.
"""

import pandas as pd
from sklearn.metrics import mean_absolute_error
from typeguard import typechecked

@typechecked
def evaluate_imputation_quality_for_all(
        imputed_dict: dict[str, pd.DataFrame],
        original: pd.DataFrame
    ) -> dict[str, float]:
    """
    Evaluates the quality of imputation for all imputed datasets by calculating
    the Mean Absolute Error (MAE) between the imputed datasets and the original dataset.

    :param imputed_dict: Dictionary with imputer names as keys and 
                        their corresponding imputed datasets as values
    :type imputed_dict: dict[pd.DataFrame]
    :param original: Original dataset without missing values
    :type original: pd.DataFrame
    :return: Dictionary with imputer names as keys and their corresponding MAE scores as values
    :rtype: dict[str, float]
    """
    mae_scores = {}

    for imputer_name, imputer_data in imputed_dict.items():
        test_mae = mean_absolute_error(imputer_data, original)
        mae_scores[imputer_name] = test_mae

    return mae_scores
