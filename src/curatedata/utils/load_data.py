"""
Module for loading datasets and performing necessary preprocessing steps
such as one-hot encoding and label encoding.
"""

import pandas as pd
from typeguard import typechecked

@typechecked
def load_dataset(path: str) -> pd.DataFrame:
    """
    """
    return pd.read_csv(path)
