"""
Module containing helper functions for the core of the application.
"""
import streamlit as st
import numpy as np
import json

from src.curatedata.llm.prompt_context import get_context_patterns
from src.curatedata.utils.helpers import load_config

config = load_config()

def get_patterns(
        dataset_name: str,
        context: dict,
        ):
    """
    Function to get patterns from the LLM based on the dataset name and context.

    Args:
        dataset_name (str): The name of the dataset for which to get patterns.
        context (dict): A dictionary containing context information for the LLM.
    Returns:
        dict: A dictionary containing the patterns retrieved from the LLM.
    """
    return get_context_patterns(
        llm_model=config["llm_agents"]["pattern"],
        dataset_name=dataset_name,
        context=context,
        path="patterns.json",
        logger=st.session_state.central_node.state["general_logger"]
    )

def import_env():
    """
    Function to import a previously exported environment from a JSON file.
    """
    sub_col1, sub_col2 = st.columns([0.5, 0.5])
    with sub_col1:
        st.file_uploader(
            "Import environment",
            type=["json"],
            key="env_importer",
            help="Upload a JSON file containing a previously exported environment.",
            width="stretch"
        )
    with sub_col2:
        st.write("")
        st.write("")
        if st.button("Import environment", type="secondary", width="stretch"):
            if "env_importer" in st.session_state and st.session_state.env_importer is not None:
                try:
                    uploaded_file = st.session_state.env_importer
                    dictionary = json.load(uploaded_file)
                    st.session_state.central_node.from_dict(dictionary)
                    st.success("Environment imported successfully!")
                except Exception as e:
                    st.error(f"Failed to import environment: {str(e)}")
            else:
                st.error("Please upload a valid JSON file containing a "
                         "previously exported environment.")

def export_env():
    """
    Function to export the current state of the environment as a JSON file.
    """
    st.download_button(
        label="Export environment",
        data=json.dumps(st.session_state.central_node.to_dict(), indent=4).encode("utf-8"),
        file_name="federated_env.json",
        mime="application/json",
        type="primary",
        width='stretch'
    )

def to_native(x):
    """
    Funtion to convert numpy data types to native Python types for serialization.
    """
    if isinstance(x, np.generic):
        return x.item()
    return x
