import json
import streamlit as st

from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.helpers import load_config

config = load_config()

def handle_dataset_change(reset_report: bool = True):
    state = st.session_state
    state.pop("context_report", None)
    state.pop("llm_patterns", None)
    state.pop("undetected_patterns", None)
    state.pop("problems_report", None)
    state.pop("report", None)
    state.pop("report_str", None)
    if reset_report:
        state.report, state.report_str = get_ydataprofiling_report_summary(
            state.current_df
        )
    st.rerun()

