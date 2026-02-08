from sklearn.datasets import load_iris
import pandas as pd
import numpy as np

from src.curatedata.profiling.statistics import fetch_statistics
from src.curatedata.profiling.models import DatasetStatistics

def test_fetch_statistics():

    iris = load_iris()
    iris_df = pd.DataFrame(data=iris.data,
                           columns=iris.feature_names)
    iris_df['target'] = iris.target

    stats = fetch_statistics(iris_df,'target')

    print(stats)

    assert isinstance(stats, DatasetStatistics)

    assert stats.n_rows == 150
    assert stats.n_features == 5
    assert len(stats.feature_types.keys())==5
    assert len(stats.missing_values_count_per_feature.keys())==5
    assert stats.missing_values_count_per_feature['sepal length (cm)']==0
    assert len(stats.numeric_summary.keys())==4
    assert len(stats.numeric_summary['sepal length (cm)'].keys())==8