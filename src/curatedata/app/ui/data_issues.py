import streamlit as st
import pandas as pd

from src.curatedata.app.helpers import handle_dataset_change
from src.curatedata.app.core.data_issues import impute_missing_values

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
    for feature, stats in st.session_state.report.get_description().variables.items():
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

    with st.popover("ℹ️"):
        st.write(
            "Untreated missing data will be filled "
            "with -9999 to allow other tools to function."
        )

    columns_to_impute = _get_columns_to_impute()

    ready = st.button("Impute Missing Values")

    if ready:
        with st.spinner("Imputing missing values..."):
            state.current_df = impute_missing_values(
                df=state.df,
                features_to_impute=columns_to_impute,
                imputation_method="MICE"
            )
        st.session_state.changed = True
        handle_dataset_change()

        st.success("Missing values imputed successfully!")

        st.markdown("#### Imputed Data Preview")

        st.markdown("**Imputed Dataset**")
        st.dataframe(
            state.current_df.head(20),
            width='stretch'
        )

def show_imbalanced_data():
    st.subheader("Imbalanced Data")

    target_information = st.session_state.report.get_description().variables.get(st.session_state["target_column"], None)

    if target_information is None:
        st.info("No target variable detected in the dataset.")
        return

    if target_information["n_distinct"] <= 1:
        st.info("Target variable has only one distinct value.")
        return

    if target_information["imbalance"] == 0:
        st.success("No imbalance detected in the target variable.")
        return

    st.warning("Imbalance detected in the target variable.")


    


def show_data_issues():
    st.title("Data Issues")

    missing_data_tab, imbalanced_data_tab = st.tabs(["Missing Data", "Imbalanced Data"])

    with missing_data_tab:
        show_missing_data()
    with imbalanced_data_tab:
        show_imbalanced_data()
