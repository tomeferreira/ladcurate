"""
Module for loading datasets and performing necessary preprocessing steps
such as one-hot encoding and label encoding.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .preprocessing import one_hot_encode

def load_dataset(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load a dataset from a CSV file, perform one-hot encoding on the features,
    and label encoding on the target variable.
    
    :param path: Path to the CSV file containing the dataset.
    :type path: str
    :return: DataFrame containing the features and Series containing the target variable.
    :rtype: tuple[DataFrame, Series[Any]]
    """
    df = pd.read_csv(path)
    x = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    x = one_hot_encode(x)
    le = LabelEncoder()
    le.fit(y)
    y = pd.Series(le.transform(y), index=df.index, name=df.columns[-1])

    return x, y
