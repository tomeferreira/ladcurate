import json
import streamlit as st
import pandas as pd

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import RandomForestRegressor

from src.curatedata.data_issues.imputation.custom_techniques.gain_wrapper import WrapperGAIN
from src.curatedata.utils.helpers import load_config
from src.curatedata.utils.preprocessing import apply_types

config = load_config()

def impute_missing_values(
        df: pd.DataFrame,
        features_to_impute: list[str],
        imputation_method: str
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

    if imputation_method == "MICE":
        df_to_impute = df.copy()
        imputed_array = IterativeImputer().fit_transform(df_to_impute)
        imputed_df_aux = pd.DataFrame(
            imputed_array,
            columns=df_to_impute.columns,
            index=df_to_impute.index
        )
        imputed_df = df.copy()
        imputed_df[features_to_impute] = imputed_df_aux[features_to_impute]
        types = {col: df[col].dtype for col in df.columns}
        imputed_df = apply_types(imputed_df, types)

        operation_ready_df = imputed_df.copy().fillna(-9999)

        return imputed_df, operation_ready_df
    else:
        raise ValueError(f"Imputation method '{imputation_method}' not supported.")
