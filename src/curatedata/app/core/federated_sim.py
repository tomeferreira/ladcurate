import streamlit as st

from src.curatedata.llm.prompt_context import get_context_patterns
from src.curatedata.utils.helpers import load_config

config = load_config()

def get_patterns(
        dataset_name: str,
        context: dict,
        ):
    return get_context_patterns(
        llm_model=config["llm_agents"]["pattern"],
        dataset_name=dataset_name,
        context=context,
        path="patterns.json",
        logger=st.session_state.simulation_setup["general_logger"]
    )
