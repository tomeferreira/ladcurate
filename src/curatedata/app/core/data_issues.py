import streamlit as st
import pandas as pd

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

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

        st.session_state.logger.log_transformation(
            operation = "Missing Data Imputation",
            operation_specific_logs = {
                "features_imputed": features_to_impute,
                "imputation_method": imputation_method
            },
            reason = "User Triggered"
        )

        st.session_state.logger.save_dataset_version(
            df = imputed_df,
            label = "After Missing Data Imputation",
            transformation = {
                "features_imputed": features_to_impute,
                "imputation_method": imputation_method
            }
        )

        return imputed_df
    else:
        raise ValueError(f"Imputation method '{imputation_method}' not supported.")
