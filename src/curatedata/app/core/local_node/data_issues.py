"""
Module for handling data issues in a local node dataset,
including missing value imputation and oversampling techniques.
"""
import streamlit as st
import pandas as pd

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from imblearn.over_sampling import SMOTENC, SMOTE, SVMSMOTE, RandomOverSampler
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.under_sampling import EditedNearestNeighbours, TomekLinks
from typeguard import typechecked

from src.curatedata.data_issues.imputation.custom_techniques.gain_wrapper import WrapperGAIN
from src.curatedata.utils.helpers import load_config
from src.curatedata.utils.preprocessing import (apply_types, normalize, one_hot_encode,
                                                denormalize, reverse_one_hot_encode)
from src.curatedata.utils.helpers import get_categorical_features, get_numeric_features
from helpers import make_dictionary_for_custom_transformation

config = load_config()

N_JOBS = config["imputation"]["n_jobs"]

@typechecked
def impute_missing_values(
        state,
        df: pd.DataFrame,
        features_to_impute: list[str],
        imputation_method: str,
        params: dict | None = None
    ) -> pd.DataFrame:
    """
    Function to impute missing values in a DataFrame using various imputation methods.
    It normalizes and encodes the data as needed, applies the specified imputation method, 
    and then reverses the transformations.

    Args:
        state: The current state of the application.
        df (pd.DataFrame): The DataFrame containing missing values to be imputed.
        features_to_impute (list[str]): List of feature names to be imputed.
        imputation_method (str): The method to use for imputation. Options include:
            - "MICE"
            - "missForest"
            - "KNN"
            - "Simple"
            - "GAIN"
        params (dict, optional): Additional parameters for the chosen imputation method.
    Returns:
        pd.DataFrame: A new DataFrame with missing values imputed.
    """

    if params is None:
        params = {}

    df_to_impute = df.copy()

    numeric_fetaures = get_numeric_features(df_to_impute, dtype=state["columns"])
    categorical_features = get_categorical_features(df_to_impute, dtype=state["columns"])

    label_mappings = {}
    for col in categorical_features:
        non_null = df_to_impute[col].dropna()
        _, uniques = pd.factorize(non_null)
        label_mappings[col] = dict(enumerate(uniques))
        df_to_impute[col] = df_to_impute[col].map({v: k for k, v in label_mappings[col].items()})

    df_to_impute, scaler = normalize(df_to_impute, numeric_fetaures)
    if imputation_method != "Simple":
        df_to_impute, encoded_columns, encoder = one_hot_encode(df_to_impute, categorical_features)
        dtypes_to_cast = {
            col: (
                ("Int64" if state["columns"][col]["type"] == "Continuous Integer" else "Float64") \
                if col not in encoded_columns else "Int64"
                )
            for col in features_to_impute
        }
    else:
        dtypes_to_cast = {
            col: (
                ("Int64" if state["columns"][col]["type"] in \
                 ["Continuous Integer", "Binary", "Categorical"] \
                 else "Float64")
                if pd.api.types.is_float_dtype(df[col]) or pd.api.types.is_integer_dtype(df[col]) \
                    or pd.api.types.is_bool_dtype(df[col]) or pd.api.types.is_numeric_dtype(df[col])
                else str(df[col].dtype)
            )
            for col in features_to_impute
        }

    if imputation_method == "MICE":
        method = IterativeImputer()
        method.set_params(**params)
    elif imputation_method == "missForest":
        random_forest_params = {
            k: v for k, v in params.items() if k in [
                "n_estimators",
                "max_depth",
                "min_samples_leaf"
            ]
        }
        remaining_params = {k: v for k, v in params.items() if k not in random_forest_params}
        method = IterativeImputer(
            estimator=RandomForestRegressor(n_jobs=N_JOBS, **random_forest_params),
            **remaining_params
        )
    elif imputation_method == "KNN":
        method = KNNImputer()
        method.set_params(**params)
    elif imputation_method == "Simple":
        method = ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="mean"), numeric_fetaures),
                ("cat", SimpleImputer(strategy="most_frequent"), categorical_features),
            ],
            remainder="passthrough"
        )
    elif imputation_method == "GAIN":
        method = WrapperGAIN()
        method.set_params(**params)
    else:
        raise ValueError(f"Imputation method '{imputation_method}' not supported.")

    if imputation_method == "Simple":
        remainder_cols = [c for c in df_to_impute.columns
                        if c not in numeric_fetaures and c not in categorical_features]
        transformed_order = numeric_fetaures + categorical_features + remainder_cols
    else:
        transformed_order = df_to_impute.columns

    imputed_array = method.fit_transform(df_to_impute)

    imputed_df_aux = pd.DataFrame(
        imputed_array,
        columns=transformed_order,
        index=df_to_impute.index
    )[df_to_impute.columns]

    if imputation_method != "Simple":
        imputed_df_aux = reverse_one_hot_encode(imputed_df_aux, encoder, categorical_features)
    imputed_df_aux = denormalize(imputed_df_aux, scaler, numeric_fetaures)

    for col in categorical_features:
        if col in label_mappings:
            col_numeric = pd.to_numeric(imputed_df_aux[col], errors="coerce")
            if not col_numeric.isnull().any():
                imputed_df_aux[col] = (
                    col_numeric
                    .round()
                    .astype("Int64")
                    .map(label_mappings[col])
                    .astype(object)
                )

    imputed_df_aux[features_to_impute] = apply_types(
        imputed_df_aux[features_to_impute],
        dtypes_to_cast
    )

    imputed_df = df.copy()
    imputed_df[features_to_impute] = imputed_df_aux[features_to_impute]


    return_df = df.copy()
    return_df[features_to_impute] = imputed_df[features_to_impute]

    state["logger"].log_transformation(
        operation = "Missing Data Imputation",
        operation_specific_logs = {
            "features_imputed": features_to_impute,
            "imputation_method": imputation_method,
            "parameters": params
        },
        reason = "User Triggered"
    )

    state["logger"].save_dataset_version(
        df = return_df,
        label = "After Missing Data Imputation",
        transformation = {
            "features_imputed": features_to_impute,
            "imputation_method": imputation_method,
            "parameters": params
        }
    )

    return return_df

@typechecked
def oversample_data(
        state,
        df: pd.DataFrame,
        target_column: str,
        oversampling_method: str = "SMOTE",
        params: dict | None = None
    ) -> pd.DataFrame:
    """
        Function to oversample the data in a DataFrame using various oversampling methods.
        It normalizes and encodes the data as needed, applies the specified method, 
        and then reverses the transformations.
    
        Args:
            state: The current state of the application.
            df (pd.DataFrame): The DataFrame to be oversampled.
            target_column (str): The name of the target column for oversampling.
            oversampling_method (str): The method to use for oversampling. Options include:
                - "SMOTE"
                - "RandomOverSampler"
                - "SMOTE-ENN"
                - "SMOTE-Tomek"
                - "SVM-SMOTE"
            params (dict, optional): Additional parameters for the chosen oversampling method.
        Returns:
            pd.DataFrame: A new DataFrame with the data oversampled.
        """

    if params is None:
        params = {}
    smote_pars = {k: v for k, v in params.items() if k in ["sampling_strategy", "k_neighbors"]}

    numeric_features = get_numeric_features(df, dtype=state["columns"])
    numeric_features = [f for f in numeric_features if f != target_column]

    categorical_features = get_categorical_features(df, dtype=state["columns"])
    categorical_features = [f for f in categorical_features if f != target_column]

    dataset_to_oversample = df.copy()
    dataset_to_oversample, scaler = normalize(dataset_to_oversample, numeric_features)

    x = dataset_to_oversample.drop(columns=[target_column])
    y = dataset_to_oversample[target_column]

    categorical_indices = [x.columns.get_loc(col) for col in categorical_features]
    if oversampling_method in ["SMOTE", "RandomOverSampler"]:
        if oversampling_method == "SMOTE":
            if categorical_features:
                method = SMOTENC(
                    categorical_features=categorical_indices,
                    **smote_pars
                )
            else:
                method = SMOTE(**params)
        else:
            method = RandomOverSampler(**params)

        x_resampled, y_resampled = method.fit_resample(x, y)

        return_df = pd.concat([x_resampled, y_resampled], axis=1)
    elif oversampling_method in ["SMOTE-ENN", "SMOTE-Tomek", "SVM-SMOTE"]:
        df_encoded, _, encoder = one_hot_encode(pd.concat([x, y], axis=1), categorical_features)
        x = df_encoded.drop(columns=[target_column])
        y = df_encoded[target_column]
        if oversampling_method == "SMOTE-ENN":
            enn_pars = {
                k: v for k, v in params.items() if k in [
                    "sampling_strategy",
                    "n_neighbors",
                    "kind_sel"
                ]
            }
            method = SMOTEENN(
                smote=SMOTE(**smote_pars),
                enn=EditedNearestNeighbours(**enn_pars)
            )
        elif oversampling_method == "SMOTE-Tomek":
            tomek_pars = {k: v for k, v in params.items() if k in ["sampling_strategy"]}
            method = SMOTETomek(
                smote=SMOTE(**smote_pars),
                tomek=TomekLinks(**tomek_pars)
            )
        elif oversampling_method == "SVM-SMOTE":
            method = SVMSMOTE(
                **smote_pars
            )
        else:
            raise ValueError(f"Oversampling method '{oversampling_method}' not supported.")
        x_resampled, y_resampled = method.fit_resample(x, y)
        return_df = pd.concat([x_resampled, y_resampled], axis=1)
        return_df = reverse_one_hot_encode(return_df, encoder, categorical_features)
    else:
        raise ValueError(f"Oversampling method '{oversampling_method}' not supported.")
    return_df = denormalize(return_df, scaler, numeric_features)

    types = df.dtypes.to_dict()
    return_df = apply_types(return_df, types)

    state["logger"].log_transformation(
        operation = "Oversampling",
        operation_specific_logs = {
            "target_column": target_column,
            "params": params,
            "imputation_method": oversampling_method
        },
        reason = "User Triggered"
    )

    state["logger"].save_dataset_version(
        df = return_df,
        label = "After Oversampling",
        transformation = {
            "target_column": target_column,
            "params": params,
            "imputation_method": oversampling_method
        }
    )

    return return_df

@typechecked
def fill_transformation_for_card(
        transformation_name:str,
        transformation_key:str,
        fields_transformed: list[str] | None = None,
        method_used: str | None = None,
        state = st.session_state
    ):
    """
    Function to fill the transformation information in the card 
    JSON structure for the given transformation.

    Args:
        transformation_name (str): The name of the transformation.
        transformation_key (str): The key for the transformation in the card.
        fields_transformed (list[str], optional): List of fields that were transformed.
        method_used (str, optional): The method used for the transformation.
        state: The current state of the application.
    """
    if transformation_name not in state["card_json"]["transformations"]["synopsis"]["types_applied"]:
        state["card_json"]["transformations"]["synopsis"]["types_applied"].append(
            transformation_name
        )
        if "transformation_type_options" not in state:
            state["transformation_type_options"] = []
        if transformation_name not in state["transformation_type_options"]:
            state["transformation_type_options"].append(transformation_name)
    ###
    ###Fields Transformed e Libraries and methods
    ###
    if transformation_key not in state["card_json"]["transformations"]["breakdown"].keys():
        if "custom_transformations" not in state:
            state["custom_transformations"] = []
        state["custom_transformations"].append(transformation_key)
        (
            state["card_json"]["transformations"]
            ["breakdown"][transformation_key]
        ) = make_dictionary_for_custom_transformation()

    if fields_transformed is not None:
        for field in fields_transformed:
            state["card_json"]["transformations"]["breakdown"][transformation_key]["fields"].append(
                {"name": field, "count":""}
            )
    if method_used is not None:
        (
            state["card_json"]["transformations"]["breakdown"]
            [transformation_key]["methods"]["platforms"]
        ).append(
            {"name": method_used, "description":""}
        )
