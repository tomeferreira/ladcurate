import streamlit as st
import pandas as pd
import logging

from src.curatedata.app.helpers import handle_dataset_change
from src.curatedata.app.core.data_issues import impute_missing_values, oversample_data
from src.curatedata.utils.helpers import get_categorical_features

log = logging.getLogger("streamlit_app")

######################
#  Helper Functions  #
######################

def _get_columns_to_impute():
    data = {
        "Feature": [],
        "Missing Values": [],
        "Missing Percentage": [],
        "Select": []
    }
    for feature, stats in st.session_state.report.variables.items():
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

######################
#  Main UI Functions #
######################

def show_missing_data():
    st.subheader("Missing Data")

    if st.session_state.df.isnull().sum().sum() == 0:
        st.success("No missing data detected in the dataset.")
        return

    state = st.session_state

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
        method = st.selectbox(
            "Select Imputation Method",
            options=imputation_options,
            index=0,
            help="For Simple imputation, mean will be used for numeric and most frequent "
                "for categorical features. Other methods may be added in the future."
        )

    columns_to_impute = _get_columns_to_impute()

    if st.button("Impute Missing Values"):
        if not columns_to_impute:
            st.warning("Please select at least one feature to impute.")
            return
        with st.spinner("Imputing missing values..."):
            log.info("[Data Issues] Imputing missing values for features: %s", columns_to_impute)
            try:
                state.imputed_df = impute_missing_values(
                    df=state.df,
                    features_to_impute=columns_to_impute,
                    imputation_method=method
                )
            except Exception as e:
                log.error("[Data Issues] Error during imputation: %s", str(e))
                st.error("An error occurred during imputation. "
                         "Try another method!\nError details: {str(e)}")
                return

    if "imputed_df" in st.session_state:
        st.markdown("#### Imputed Dataset")
        st.dataframe(st.session_state.imputed_df)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Accept Imputed Data"):
                state.df = state.imputed_df
                state.pop("imputed_df", None)
                log.info("[Data Issues] Missing values imputed successfully.")
                state.changed = True
                handle_dataset_change()
        with col2:
            if st.button("Reject Imputed Data"):
                state.pop("imputed_df", None)
                st.info("Imputed data rejected.")
                st.rerun()

def show_imbalanced_data():
    st.subheader("Imbalanced Data")

    categorical_features = get_categorical_features(
        st.session_state.df,
        dtype=st.session_state.columns
    )

    if len(categorical_features) == 0:
        st.info("No categorical features detected in the dataset.")
        return

    elif len(categorical_features) == 1:
        st.info("Only one categorical feature detected in the dataset. "
                "Assuming it is the oversampling target variable.")
        col = categorical_features[0]
    else:
        st.info("Please address missing data issues before oversampling.")

        col = st.selectbox(
            "Select the target variable for oversampling",
            options=categorical_features,
            index=0
        )

    target_information = st.session_state.report.variables.get(
        col,
        None
    )

    if target_information["n_distinct"] <= 1:
        st.info("Target variable has only one distinct value.")
        return

    if target_information["imbalance"] == 0:
        st.success("No imbalance detected in the target variable.")
        return

    imbal = min(
        target_information["value_counts_without_nan"].values
        )/max(
            target_information["value_counts_without_nan"].values
        )

    col1, col2 = st.columns([0.5, 0.5])

    general_data = pd.DataFrame({
        "Number of Labels": [target_information["n_distinct"]],
        "Imbalance Ratio (Minority Class Count / Majority Class Count)": 
            [round(
                imbal,
                3
            )]
    })

    with col1:
        st.dataframe(general_data, hide_index=True)

    category_data = pd.DataFrame(
        target_information["value_counts_without_nan"].items(),
        columns=["Category", "Count"]
    ).sort_values("Count", ascending=False).reset_index(drop=True)

    with col2:
        st.dataframe(category_data, hide_index=True)

    st.session_state.sampling_strategy = st.selectbox(
        "Select Oversampling Strategy",
        options=["auto", "minority", "not minority", "all", "custom"],
        index=0,
    )
    if st.session_state.sampling_strategy == "custom":
        st.session_state.custom_sampling_strategy = st.number_input(
            "Desired Imbalance Ratio (Minority Class Count / Majority Class Count)",
            min_value=float(round(imbal, 2) + 0.01),
            # Added 0.01 to ensure the custom ratio is greater than the current imbalance ratio
            value=float(1.0),
            step=float(0.01)
        )

    if st.session_state.df.isna().sum().sum() > 0:
        if "oversample" in st.session_state and st.session_state.oversample:
            pass
        else:
            st.warning("If you wish to oversample anyway, missing values will be treatead "
                       "as min-1/ a different category. Oversampling results may be negatively "
                       "impacted.")
            if st.button("Oversample Data"):
                st.session_state.oversample = True
                st.rerun()
            return

    if st.button("Oversample Data") \
        or ("oversample" in st.session_state and st.session_state.oversample):
        with st.spinner("Oversampling data..."):
            log.info("[Data Issues] Oversampling data for variable: %s", col)
            if "oversample" in st.session_state and st.session_state.oversample:
                log.info("[Data Issues] Oversampling initiated despite presence of missing values.")
                df = st.session_state.df.copy()
                sentinels = {}
                for col in df:
                    if col in categorical_features:
                        df[col] = df[col].fillna("__MISSING__")
                    else:
                        if df[col].isna().sum() > 0:
                            sentinel = df[col].min() - 1
                            sentinels[col] = sentinel
                            df[col] = df[col].fillna(sentinel)
            else:
                log.info("[Data Issues] No missing values detected. Proceeding with oversampling.")
                df = st.session_state.df
            st.session_state.oversampled_df = oversample_data(
                df=df,
                target_column=col,
                oversampling_method="SMOTE",
                sampling_strategy=st.session_state.sampling_strategy
                                  if st.session_state.sampling_strategy != "custom"
                                  else st.session_state.custom_sampling_strategy
            )
            if "oversample" in st.session_state and st.session_state.oversample:
                log.info("[Data Issues] Oversampling completed with missing "
                         "values treated as min-1/__MISSING__.")
                log.info("[Data Issues] Transforming oversampled data to original "
                         "format by replacing min-1/__MISSING__ with NaN.")
                for col in st.session_state.oversampled_df:
                    if col in categorical_features:
                        st.session_state.oversampled_df[col] = (
                            st.session_state.oversampled_df[col].replace("__MISSING__", pd.NA)
                        )
                for col, sentinel in sentinels.items():
                    st.session_state.oversampled_df[col] = (
                        st.session_state.oversampled_df[col].replace(sentinel, pd.NA)
                    )
            st.session_state.oversample = False

    if "oversampled_df" in st.session_state:
        st.markdown("#### Oversampled Dataset")
        st.dataframe(st.session_state.oversampled_df)

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Accept Oversampled Data"):
                with st.spinner("Accepting oversampled data..."):
                    st.session_state.df = st.session_state.oversampled_df
                    log.info("[Data Issues] Data oversampled successfully.")
                    st.session_state.pop("oversampled_df", None)
                    st.session_state.changed = True
                    handle_dataset_change()
        with col2:
            if st.button("Reject Oversampled Data"):
                st.session_state.pop("oversampled_df", None)
                st.info("Oversampled data rejected.")
                st.rerun()


def show_data_issues():
    st.title("Data Issues")

    missing_data_tab, imbalanced_data_tab = st.tabs(["Missing Data", "Imbalanced Data"])

    with missing_data_tab:
        show_missing_data()
    with imbalanced_data_tab:
        show_imbalanced_data()
