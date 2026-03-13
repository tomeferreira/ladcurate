"""
Module for evaluating the performance of classifiers on a given dataset.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import f1_score, accuracy_score
from imblearn.metrics import geometric_mean_score
from typeguard import typechecked

@typechecked
def evaluate_classification(
        classifiers: dict[str,BaseEstimator],
        x_train: pd.DataFrame,
        x_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series
    ) -> dict[str,dict[str, float]]:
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

    if len(y_test) == 0 or len(y_train) == 0:
        for name in classifiers.keys():
            scores[name] = {"f1": 0.0, "g_mean": 0.0, "accuracy": 0.0}
    else:
        for name, clf in classifiers.items():
            clf.fit(x_train, y_train)
            y_pred = clf.predict(x_test)
            if len(labels) == 2:
                score_f1 = f1_score(y_test, y_pred, average="binary")
                score_g_mean = geometric_mean_score(y_test, y_pred, average="binary")
                score_acc = accuracy_score(y_test, y_pred)
            else:
                score_f1 = f1_score(y_test, y_pred, average="macro")
                score_g_mean = geometric_mean_score(y_test, y_pred, average="multiclass")
                score_acc = accuracy_score(y_test, y_pred)
            scores[name] = {"f1": round(score_f1,4),
                            "g_mean": round(score_g_mean,4),
                            "accuracy": round(score_acc,4)}

    return scores
