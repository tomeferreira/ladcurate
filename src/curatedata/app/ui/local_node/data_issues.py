"""
Module for the visualisation of the Data Issues page in the local node UI.
"""
import streamlit as st
import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import LabelEncoder
from pyampute.exploration.mcar_statistical_tests import MCARTest

from src.curatedata.app.helpers import handle_dataset_change
from src.curatedata.app.core.local_node.data_issues import impute_missing_values, oversample_data, fill_transformation_for_card
from src.curatedata.utils.helpers import get_categorical_features

log = logging.getLogger("streamlit_app")

######################
#  Helper Functions  #
######################

def _get_columns_to_impute(state):
    data = {
        "Feature": [],
        "Missing Values": [],
        "Missing Percentage": [],
        "Select": []
    }
    for feature, stats in state["report"].variables.items():
        if stats['n_missing'] > 0:
            data["Feature"].append(feature)
            data["Missing Values"].append(stats['n_missing'])
            data["Missing Percentage"].append(f"{round(stats['p_missing'] * 100, 3)} %")
            data["Select"].append(False)
    edited_data = st.data_editor(
        pd.DataFrame(data),
        column_config={
            "Select": st.column_config.CheckboxColumn(
                "Select",
                help="Select rows",
                default=False,
            )
        },
        disabled=["Feature", "Missing Values", "Missing Percentage"],
        hide_index=True,
    )

    selected_rows = edited_data[edited_data["Select"] == True]

    return selected_rows["Feature"].tolist()

@st.dialog("⚙️ Parameter Choice", width="medium")
def _set_parameters_for_method(
    state,
    method,
    imbal: int | None = None,
    function: str = 'oversample'
):
    if method == "SMOTE":
        parameters = {
            "k_neighbors": {
                "default": 5,
                "min": 1,
                "max": state["dataset"].shape[0],
                "step": 1,
                "can_be_none": False
            },
            "sampling_strategy": {
                "default": "auto",
                "options": ["auto", "minority", "not minority", "all", "custom"],
                "can_be_none": False
            }
        }
    elif method == "SMOTE-ENN":
        parameters = {
            "k_neighbors": {
                "default": 5,
                "min": 1,
                "max": state["dataset"].shape[0],
                "step": 1,
                "can_be_none": False
            },
            "n_neighbors": {
                "default": 3,
                "min": 1,
                "max": state["dataset"].shape[0],
                "step": 1,
                "can_be_none": False
            },
            "kind_sel": {
                "default": "all",
                "options": ["all", "mode"],
                "can_be_none": False
            },
            "sampling_strategy": {
                "default": "auto",
                "options": ["auto", "minority", "not minority", "all", "custom"],
                "can_be_none": False
            }
        }
    elif method == "SMOTE-Tomek":
        parameters = {
            "k_neighbors": {
                "default": 5,
                "min": 1,
                "max": state["dataset"].shape[0],
                "step": 1,
                "can_be_none": False
            },
            "sampling_strategy": {
                "default": "auto",
                "options": ["auto", "minority", "not minority", "all", "custom"],
                "can_be_none": False
            }
        }
    elif method == "SVM-SMOTE":
        parameters = {
            "k_neighbors": {
                "default": 5,
                "min": 1,
                "max": state["dataset"].shape[0],
                "step": 1,
                "can_be_none": False
            },
            "m_neighbors": {
                "default": 10,
                "min": 1,
                "max": state["dataset"].shape[0],
                "step": 1,
                "can_be_none": False
            },
            "sampling_strategy": {
                "default": "auto",
                "options": ["auto", "minority", "not minority", "all", "custom"],
                "can_be_none": False
            }
        }
    elif method == "MICE":
        parameters = {
            "max_iter": {
                "default": 10,
                "min": 1,
                "max": 100,
                "step": 1,
                "can_be_none": False
            },
            "tol": {
                "default": 0.001,
                "min": 0.0001,
                "max": 0.1,
                "step": 0.0001,
                "can_be_none": False
            },
            "initial_strategy": {
                "default": "mean",
                "options": ["mean", "median", "most_frequent", "constant"],
                "can_be_none": False
            }
        }
    elif method == "missForest":
        parameters = {
            "max_iter": {
                "default": 10,
                "min": 1,
                "max": 100,
                "step": 1,
                "can_be_none": False
            },
            "tol": {
                "default": 0.001,
                "min": 0.0001,
                "max": 0.1,
                "step": 0.0001,
                "can_be_none": False
            },
            "initial_strategy": {
                "default": "mean",
                "options": ["mean", "median", "most_frequent", "constant"],
                "can_be_none": False
            },
            "n_estimators": {
                "default": 100,
                "min": 1,
                "max": 1000,
                "step": 1,
                "can_be_none": False
            },
            "max_depth": {
                "default": None,
                "min": 1,
                "max": 100,
                "step": 1,
                "can_be_none": True
            },
            "min_samples_leaf": {
                "default": 1,
                "min": 1,
                "max": 20,
                "step": 1,
                "can_be_none": False
            }
        }
    elif method == "KNN":
        parameters = {
            "n_neighbors": {
                "default": 5,
                "min": 1,
                "max": state["dataset"].shape[0],
                "step": 1,
                "can_be_none": False
            },
            "weights": {
                "default": "uniform",
                "options": ["uniform", "distance"],
                "can_be_none": False
            }
        }
    elif method == "GAIN":
        parameters = {
            "batch_size": {
                "default": 64,
                "min": 32,
                "max": 512,
                "step": 32,
                "can_be_none": False
            },
            "hint_rate": {
                "default": 0.9,
                "min": 0.0,
                "max": 1.0,
                "step": 0.01,
                "can_be_none": False
            },
            "alpha": {
                "default": 100,
                "min": 1,
                "max": 100,
                "step": 1,
                "can_be_none": False
            },
            "iterations": {
                "default": 200,
                "min": 1,
                "max": 10000,
                "step": 1,
                "can_be_none": False
            }
        }
    else:
        parameters = {}

    st.markdown(f"### Select the parameters for {method}")

    params = {}
    for param_name, param_info in parameters.items():
        if not param_info.get("can_be_none", False):
            set_to_none = False if param_info["default"] is not None else True
            if "step" in param_info:
                params[param_name] = st.number_input(
                    param_name,
                    value=param_info["default"],
                    min_value=param_info["min"],
                    max_value=param_info["max"],
                    step=param_info["step"],
                    format="%.4f" if isinstance(param_info["default"], float) else "%d",
                    key=f"{method}_{param_name}",
                    disabled=set_to_none
                )
            elif "options" in param_info:
                params[param_name] = st.selectbox(
                    param_name,
                    param_info["options"],
                    index=param_info["options"].index(param_info["default"]),
                    key=f"{method}_{param_name}"
                )
                if "custom" in param_info["options"] and imbal is not None:

                    custom_value = st.number_input(
                        "Desired Imbalance Ratio (Minority Class Count / Majority Class Count)",
                        min_value=float(round(imbal, 2) + 0.01),
                        # Added 0.01 to ensure the ratio is greater than the current imb ratio
                        value=float(1.0),
                        step=float(0.01),
                        disabled=params[param_name] != "custom",
                        key=f"{method}_custom_sampling_strategy"
                    )
                    params[param_name] = custom_value if params[param_name] == "custom" \
                                         else params[param_name]
            else:
                params[param_name] = st.slider(
                    param_name,
                    value=param_info["default"],
                    min_value=param_info["min"],
                    max_value=param_info["max"],
                    step=1,
                    key=f"{method}_{param_name}",
                    disabled=set_to_none
                )
        else:
            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                if "step" in param_info:
                    params[param_name] = st.number_input(
                        param_name,
                        value=param_info["default"],
                        min_value=param_info["min"],
                        max_value=param_info["max"],
                        step=param_info["step"],
                        key=f"{method}_{param_name}"
                    )
            with col2:
                st.write("")
                if st.checkbox(
                    f"Set {param_name} to None",
                    key=f"{method}_{param_name}_none_checkbox"
                ):
                    params[param_name] = None

    if st.button("Save Parameters", width="stretch"):
        if function == 'oversample':
            st.session_state.oversampling_parameters = params
        if function == 'impute':
            st.session_state.imputation_parameters = params
        st.rerun()

def _reset_oversampling_parameters():
    st.session_state.pop("oversampling_parameters", None)

def _render_target_and_method_selectors(state, categorical_features):
    imbalance_options = ["SMOTE", "RandomOverSampler", "SVM-SMOTE", "SMOTE-ENN", "SMOTE-Tomek"]

    if len(categorical_features) == 1:
        st.session_state.imb_target_col = categorical_features[0]
    if state["dataset"].isna().sum().sum() > 0:
        st.info("Please address missing data issues before oversampling.")

    col1, col2 = st.columns(2)

    with col1:
        st.session_state.imb_target_col = st.selectbox(
            "Select the target variable for oversampling",
            options=categorical_features,
        )

    with col2:
        subcol1, subcol2 = st.columns([0.9, 0.1])
        with subcol1:
            st.session_state.imb_method = st.selectbox(
                "Select Oversampling Method",
                options=imbalance_options,
                help="SMOTE uses SMOTENC when both categorical and numerical features are present.",
                on_change=_reset_oversampling_parameters
            )
        with subcol2:
            st.write("")
            method = st.session_state.imb_method
            if st.button(
                "⚙️",
                help="Change method's parameters",
                key="imbalance_method_params",
                width="stretch"
            ):
                if method == "RandomOverSampler":
                    st.toast("No parameters available for this method!")
                elif method in imbalance_options:
                    imbal = _get_imbalance_ratio(
                        state["report"].variables.get(st.session_state.imb_target_col)
                    )
                    _set_parameters_for_method(state, method, imbal)
                else:
                    st.toast("No parameters available for this method yet!")

def _get_imbalance_ratio(target_info):
    counts = target_info["value_counts_without_nan"].values
    return min(counts) / max(counts)

def _render_imbalance_summary(target_info):
    imbal = _get_imbalance_ratio(target_info)
    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(pd.DataFrame({
            "Number of Labels": [target_info["n_distinct"]],
            "Imbalance Ratio (Minority / Majority)": [round(imbal, 3)],
        }), hide_index=True)
    with col2:
        st.dataframe(
            pd.DataFrame(
                target_info["value_counts_without_nan"].items(),
                columns=["Category", "Count"]
            ).sort_values("Count", ascending=False).reset_index(drop=True),
            hide_index=True
        )

def _check_missing_values_guard(state):
    has_missing = state["dataset"].isna().sum().sum() > 0
    already_confirmed = st.session_state.get("oversample") or "oversampled_df" in state
    if has_missing and not already_confirmed:
        st.warning(
            "Missing values detected. Oversampling anyway will treat them as "
            "min-1 / a separate category, which may negatively impact results."
        )
        if st.button("Oversample Data", width="stretch"):
            st.session_state.oversample = True
            st.rerun()
        return False
    return True

def _run_oversampling(state, target_col, method, categorical_features):
    with st.spinner("Oversampling data..."):
        df = state["dataset"].copy()
        sentinels = {}

        if st.session_state.get("oversample"):
            log.info("[Data Issues] Oversampling despite missing values.")
            for col_name in df:
                if col_name in categorical_features:
                    df[col_name] = df[col_name].fillna("__MISSING__")
                elif df[col_name].isna().sum() > 0:
                    sentinel = df[col_name].min() - 1
                    sentinels[col_name] = sentinel
                    df[col_name] = df[col_name].fillna(sentinel)
        state["oversampled_df"] = oversample_data(
            state=state,
            df=df,
            target_column=target_col,
            oversampling_method=method,
            params=st.session_state.get("oversampling_parameters", {})
        )

        # Restore sentinel values back to NaN
        for col_name, sentinel in sentinels.items():
            state["oversampled_df"][col_name] = (
                state["oversampled_df"][col_name].replace(sentinel, np.nan)
            )
        for col_name in categorical_features:
            state["oversampled_df"][col_name] = (
                state["oversampled_df"][col_name].replace("__MISSING__", pd.NA)
            )

        st.session_state.oversample = False
        log.info("[Data Issues] Oversampling complete for variable: %s", target_col)

def _render_oversampled_result(state):
    st.markdown("#### Oversampled Dataset")
    df = state["oversampled_df"]
    bool_cols = df.select_dtypes(include=["bool", "boolean", "object"]).columns
    st.dataframe(df.astype({c: "string" for c in bool_cols}))
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Accept Oversampled Data", width="stretch"):
            with st.spinner("Accepting..."):
                state["dataset"] = state["oversampled_df"]
                state.pop("oversampled_df", None)
                state["changed"] = True
                log.info("[Data Issues] Oversampled data accepted.")
                fill_transformation_for_card(
                    transformation_name="Oversampling",
                    transformation_key="oversampling",
                    fields_transformed=[st.session_state.imb_target_col],
                    method_used=st.session_state.imb_method,
                    state=state
                )
                handle_dataset_change(state)
    with col2:
        if st.button("Reject Oversampled Data", width="stretch"):
            state.pop("oversampled_df", None)
            log.info("[Data Issues] Oversampled data rejected.")
            st.rerun()

######################
#  Main UI Functions #
######################

def show_missing_data(state):
    """
    Displays the Missing Data section of the Data Issues page in the local node UI.

    Args:
        state: The current node state.
    """
    st.subheader("Missing Data")

    if state["dataset"].isnull().sum().sum() == 0:
        st.success("No missing data detected in the dataset.")
        return

    st.markdown("#### Missing Data Mechanism")
    df_copy = state["dataset"].copy()
    for col in df_copy.select_dtypes(include=["object", "string", "category"]).columns:
        mask = df_copy[col].notna()
        codes = LabelEncoder().fit_transform(df_copy.loc[mask, col].astype(str))
        df_copy[col] = (
            pd.Series(codes, index=df_copy.index[mask])
            .reindex(df_copy.index)
            .astype("Int64")
        )
    mt = MCARTest(method="little")
    
    state["mcar_little"] = mt.little_mcar_test(df_copy)

    data = {
        "MCAR Little Test p-value": [state["mcar_little"]],
        "Interpretation": ["Likely MCAR" if state["mcar_little"] > 0.05 else "Not MCAR"]
    }

    df = pd.DataFrame(data)
    st.dataframe(df, hide_index=True)

    st.markdown("#### Select Features to Impute")

    col1,col2 = st.columns([0.5, 0.5])

    imputation_options = [
        "MICE",
        "missForest",
        "KNN",
        "GAIN",
        "Simple"
    ]

    with col1:
        st.write("")
        with st.popover("ℹ️"):
            st.write(
                "Untreated missing data will be automatically filled "
                "before being used by other tools to allow them to function."
            )
    with col2:
        subcol1, subcol2 = st.columns([0.9, 0.1])
        with subcol1:
            method = st.selectbox(
                "Select Imputation Method",
                options=imputation_options,
                index=0,
                help="For Simple imputation, mean will be used for numeric and most frequent "
                    "for categorical features. Other methods may be added in the future."
            )
        with subcol2:
            st.write("")
            if st.button(
                "⚙️",
                help=("Change method's parameters. "
                      "Only some parameters for certain methods are currently "
                      "available, the remaining will use default values."),
                key="imputation_method_params",
                width="stretch"
            ):
                if method == "Simple":
                    st.toast("No parameters available for this method!")
                else:
                    _set_parameters_for_method(state, method, function='impute')

    columns_to_impute = _get_columns_to_impute(state)

    if st.button("Impute Missing Values", width="stretch"):
        if not columns_to_impute:
            st.warning("Please select at least one feature to impute.")
            return
        with st.spinner("Imputing missing values..."):
            log.info("[Data Issues] Imputing missing values for features: %s", columns_to_impute)
            try:
                state["imputed_df"] = impute_missing_values(
                    state=state,
                    df=state["dataset"].copy(),
                    features_to_impute=columns_to_impute,
                    imputation_method=method,
                    params=st.session_state.get("imputation_parameters", {})
                )
            except Exception as e:
                log.exception("[Data Issues] Error during imputation")
                st.error(
                    "An error occurred during imputation. "
                    f"Try another method!\nError details: {str(e)}"
                )
                return

    if "imputed_df" in state:
        st.markdown("#### Imputed Dataset")
        df = state["imputed_df"]
        bool_cols = df.select_dtypes(include=["bool", "boolean", "object"]).columns
        st.dataframe(df.astype({c: "string" for c in bool_cols}))
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Accept Imputed Data", width="stretch"):
                state["dataset"] = state["imputed_df"].copy()
                state.pop("imputed_df", None)
                log.info("[Data Issues] Missing values imputed successfully.")
                state["changed"] = True
                fill_transformation_for_card(
                    transformation_name="Cleaning Missing Values",
                    transformation_key="cleaning_missing_values",
                    fields_transformed=columns_to_impute,
                    method_used=method,
                    state=state
                )
                handle_dataset_change(state)
        with col2:
            if st.button("Reject Imputed Data", width="stretch"):
                state.pop("imputed_df", None)
                st.info("Imputed data rejected.")
                st.rerun()

def show_imbalanced_data(state):
    """
    Displays the Imbalanced Data section of the Data Issues page in the local node UI.

    Args:
        state: The current node state.
    """
    st.subheader("Imbalanced Data")

    categorical_features = get_categorical_features(
        state["dataset"],
        dtype=state["columns"]
    )

    if len(categorical_features) == 0:
        st.info("No categorical features detected in the dataset.")
        return

    _render_target_and_method_selectors(state, categorical_features)

    target_col = st.session_state.get("imb_target_col", categorical_features[0])
    method = st.session_state.get("imb_method", "SMOTE")

    target_info = state["report"].variables.get(target_col)

    if target_info["n_distinct"] <= 1:
        st.info("Target variable has only one distinct value.")
        return
    if target_info["imbalance"] == 0:
        st.success("No imbalance detected in the target variable.")
        return

    _render_imbalance_summary(target_info)

    if not _check_missing_values_guard(state):
        return

    if st.button("Oversample Data", width="stretch") or st.session_state.get("oversample"):
        _run_oversampling(state, target_col, method, categorical_features)

    if "oversampled_df" in state:
        _render_oversampled_result(state)

def show_data_issues(state):
    """
    Main function to render the Data Issues page in the local node UI.

    Args:
        state: The current node state.
    """
    st.title("Data Issues")

    missing_data_tab, imbalanced_data_tab = st.tabs(["Missing Data", "Imbalanced Data"])

    with missing_data_tab:
        show_missing_data(state)
    with imbalanced_data_tab:
        show_imbalanced_data(state)
