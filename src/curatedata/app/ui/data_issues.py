import streamlit as st

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import RandomForestRegressor

from src.curatedata.data_issues.imputation.custom_techniques.gain_wrapper import WrapperGAIN
from src.curatedata.app.core.data_issues import handle_missing_data, show_agent_advice

def show_missing_data():
    st.subheader("Missing Data")

    if st.session_state.df.isnull().sum().sum() == 0:
        st.success("No missing data detected in the dataset.")
        return

    show_agent_advice(st.session_state)

    if "missing_data_options" not in st.session_state:
        st.session_state.missing_data_options = {
                                                "MICE": IterativeImputer(),
                                                "GAIN": WrapperGAIN(),
                                                "missForest": IterativeImputer(estimator=RandomForestRegressor(n_jobs=4)),
                                                "kNN": KNNImputer(),
                                                "Mean Imputation": SimpleImputer(strategy="mean"),
                                                "Deletion": None
                                            }

    method = st.selectbox(
        "Select a method to handle missing data:",
        st.session_state.missing_data_options.keys()
    )

    st.button(
        "Apply Method",
        width="stretch",
        on_click=handle_missing_data(
            df=st.session_state.df,
            method=method,
            session_state=st.session_state
        )
    )

def show_imbalanced_data():
    st.subheader("Imbalanced Data")

def show_data_issues():
    st.title("Data Issues")

    missing_data_tab, imbalanced_data_tab = st.tabs(["Missing Data", "Imbalanced Data"])

    with missing_data_tab:
        show_missing_data()
    with imbalanced_data_tab:
        show_imbalanced_data()
