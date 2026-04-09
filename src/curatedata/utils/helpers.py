import os
import yaml
import pandas as pd
from typeguard import typechecked

def load_config() -> dict:
    path = os.path.join("src","curatedata","resources","config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config

@typechecked
def get_categorical_features(df: pd.DataFrame, max_unique: int = 5) -> list[str]:
    categorical = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    for col in df.select_dtypes(include=["integer"]).columns:
        if df[col].nunique() <= max_unique:
            categorical.append(col)

    return categorical

@typechecked
def get_numeric_features(df: pd.DataFrame) -> list[str]:
    categorical = set(get_categorical_features(df))
    numeric = df.select_dtypes(include=["number"]).columns
    return [col for col in numeric if col not in categorical]
