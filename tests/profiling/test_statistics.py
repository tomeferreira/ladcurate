from sklearn.datasets import load_iris
import pandas as pd

from src.curatedata.profiling.statistics import fetch_statistics
from src.curatedata.profiling.models import DatasetStatistics

################################
#    Fetch Statistics tests    #
################################

def test_fetch_statistics_general():

    iris = load_iris()
    iris_df = pd.DataFrame(data=iris.data,
                           columns=iris.feature_names)
    iris_df['target'] = iris.target

    stats = fetch_statistics(iris_df,'target')

    assert isinstance(stats, DatasetStatistics)

    assert stats.n_rows == 150
    assert stats.n_features == 5
    assert len(stats.feature_types.keys())==5
    assert len(stats.missing_values_count_per_feature.keys())==5
    assert stats.missing_values_count_per_feature['sepal length (cm)']==0
    assert len(stats.numeric_summary.keys())==4
    assert len(stats.numeric_summary['sepal length (cm)'].keys())==8
    assert stats.n_classes == 3
    assert stats.complexity_metrics is not None
    assert stats.categorical_summary is not None

def test_fetch_statistics_no_target():

    iris = load_iris()
    iris_df = pd.DataFrame(data=iris.data,
                           columns=iris.feature_names)

    stats = fetch_statistics(iris_df)

    assert isinstance(stats, DatasetStatistics)

    assert stats.n_rows == 150
    assert stats.n_features == 4
    assert len(stats.feature_types.keys())==4
    assert len(stats.missing_values_count_per_feature.keys())==4
    assert stats.missing_values_count_per_feature['sepal length (cm)']==0
    assert len(stats.numeric_summary.keys())==4
    assert len(stats.numeric_summary['sepal length (cm)'].keys())==8
    assert stats.n_classes is None
    assert stats.complexity_metrics is None
    assert stats.categorical_summary is None

def test_fetch_statistics_no_numeric():

    iris = load_iris()
    iris_df = pd.DataFrame(data=iris.target,
                           columns=['target'])

    stats = fetch_statistics(iris_df)

    assert isinstance(stats, DatasetStatistics)

    assert stats.n_rows == 150
    assert stats.n_features == 1
    assert len(stats.feature_types.keys())==1
    assert len(stats.missing_values_count_per_feature.keys())==1
    assert stats.missing_values_count_per_feature['target']==0
    assert stats.numeric_summary is None
    assert stats.categorical_summary is not None
