"""
Module for loading datasets.
"""

import pandas as pd
from typeguard import typechecked
from visions import typesets

@typechecked
def load_dataset(path) -> pd.DataFrame:
    """
    Load a dataset from the specified path or file-like object, supporting various file formats.
    The function infers the data types of the columns and casts them accordingly.

    Args:
        path (str or file-like object): The path to the dataset file or a file-like object.
    Returns:
        pd.DataFrame: A pandas DataFrame containing the loaded dataset with inferred data types.
    """
    if hasattr(path, "read"):
        name = path.name
    else:
        name = str(path)

    extension = "." + name.split(".")[-1].lower()
    if extension == ".csv":
        df = pd.read_csv(path)
    elif extension == ".json":
        df = pd.read_json(path)
    elif extension == ".jsonl":
        df = pd.read_json(path, lines=True)
    elif extension == ".dta":
        df = pd.read_stata(path)
    elif extension == ".tsv":
        df = pd.read_csv(path, sep="\t")
    elif extension in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    elif extension == ".parquet":
        df = pd.read_parquet(path)
    elif extension in [".hdf", ".h5"]:
        df = pd.read_hdf(path)
    elif extension in [".sas7bdat", ".xpt"]:
        df = pd.read_sas(path)
    elif extension in [".pkl", ".pickle"]:
        df = pd.read_pickle(path)
    else:
        raise ValueError(f"Unsupported file extension: {extension}")

    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"File did not load as a DataFrame (got {type(df).__name__})")

    typeset = typesets.StandardSet()
    cleaned_df = typeset.cast_to_inferred(df)

    return cleaned_df
