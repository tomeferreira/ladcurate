"""
Module for evaluating the performance of classifiers on a given dataset.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import f1_score
from typeguard import typechecked

@typechecked
def evaluate_classification(
        classifiers: dict[str,BaseEstimator],
        x_train: pd.DataFrame,
        x_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series
    ) -> dict[str,float]:
    """
    Function to evaluate the performance of multiple classifiers on a given dataset.

    :param classifiers: Dictionary of classifiers to evaluate,
                        where keys are classifier names and values are classifier instances
    :type classifiers: dict[str, BaseEstimator]
    :param x_train: Training data
    :type x_train: pd.DataFrame
    :param x_test: Test data
    :type x_test: pd.DataFrame
    :param y_train: Training target
    :type y_train: pd.Series
    :param y_test: Test target
    :type y_test: pd.Series
    :return: Dictionary of classifier names and their corresponding scores
    :rtype: dict[str, float]
    """

    scores = {}

    labels = np.unique(y_test)

    for name, clf in classifiers.items():
        clf.fit(x_train, y_train)
        y_pred = clf.predict(x_test)
        if len(labels) == 2:
            score = f1_score(y_test, y_pred, average='binary')
        else:
            score = f1_score(y_test, y_pred, average='macro')
        scores[name] = score

    return scores
