"""
Module for loading datasets and performing necessary preprocessing steps
such as one-hot encoding and label encoding.
"""

import pandas as pd
from typeguard import typechecked
from visions import typesets

@typechecked
def load_dataset(path: str) -> pd.DataFrame:
    """
    """
    df = pd.read_csv(path)

    typeset = typesets.StandardSet()
    cleaned_df = typeset.cast_to_inferred(df)

    return cleaned_df
