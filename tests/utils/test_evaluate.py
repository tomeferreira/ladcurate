import sys
import pathlib
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.utils.evaluate import evaluate_classification


########################
#    Evaluate tests    #
########################
def test_evaluate_classification_binary():

    x_train = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    y_train = pd.Series([0, 0, 1, 1, 1])

    x_test = pd.DataFrame({
        "feature1": [3, 4],
        "feature2": [30, 40]
    })

    y_test = pd.Series([1, 1])

    classifiers = {
        "Logistic Regression": LogisticRegression()
    }

    scores = evaluate_classification(classifiers, x_train, x_test, y_train, y_test)

    assert "Logistic Regression" in scores
    assert ["f1", "g_mean", "accuracy"] == list(scores["Logistic Regression"].keys())
    assert isinstance(scores["Logistic Regression"]["f1"], float)

def test_evaluate_classification_multiclass():

    x_train = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [10, 20, 30, 40, 50]
    })

    y_train = pd.Series([0, 0, 1, 1, 2])

    x_test = pd.DataFrame({
        "feature1": [3, 4],
        "feature2": [30, 40]
    })

    y_test = pd.Series([1, 2])

    classifiers = {
        "Logistic Regression": LogisticRegression()
    }

    scores = evaluate_classification(classifiers, x_train, x_test, y_train, y_test)

    assert "Logistic Regression" in scores
    assert ["f1", "g_mean", "accuracy"] == list(scores["Logistic Regression"].keys())
    assert isinstance(scores["Logistic Regression"]["f1"], float)
