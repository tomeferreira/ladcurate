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

    Args:
        classifiers (dict[str,BaseEstimator]): Dictionary of classifiers to evaluate, \
                     where keys are classifier names and values are classifier instances
        x_train (pd.DataFrame): Training data
        x_test (pd.DataFrame): Test data
        y_train (pd.Series): Training target
        y_test (pd.Series): Test target
    Returns:
        dict[str,dict[str, float]]: Dictionary of classifier names and their corresponding scores \
            for f1, g_mean, and accuracy metrics
    Raises:
        ValueError: If there are missing values in the input data or if \
                    the training set has only one class
    """

    scores = {}

    labels = np.unique(y_train)

    if len(y_test) == 0 or len(y_train) == 0:
        for name in classifiers.keys():
            scores[name] = {"f1": 0.0, "g_mean": 0.0, "accuracy": 0.0}
        return scores

    if len(x_train) != len(y_train):
        raise ValueError(
            f"Length mismatch between x_train ({len(x_train)}) and y_train ({len(y_train)})."
        )

    if y_train.isna().any() or y_test.isna().any() \
        or x_train.isna().any().any() or x_test.isna().any().any():
        raise ValueError("Missing values detected.")

    if y_train.nunique() < 2:
        raise ValueError(
            f"Training set has only one class: {y_train.unique()}"
        )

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
