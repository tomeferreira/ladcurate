import streamlit as st
import logging

from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.helpers import load_config

from core.data_card_editor import get_dataset_snapshot, get_description_statistics

log = logging.getLogger("streamlit_app")
config = load_config()

def auto_fill_card_json():
    state = st.session_state
    state.card_json["dataset_overview"]["dataset_snapshot"] = get_dataset_snapshot(state)
    state.card_json["dataset_overview"]["description_statistics"]["features"] = get_description_statistics(state)


def handle_dataset_change(reset_report: bool = True):
    log.info("[Dataset Change] Dataset change detected. Resetting state and regenerating report.")
    state = st.session_state
    state.pop("undetected_patterns", None)
    state.pop("problems_report", None)
    state.pop("report", None)
    state.pop("report_str", None)
    state.pop("method_chosen_and_params", None)
    if reset_report:
        state.report, state.report_str = get_ydataprofiling_report_summary(
            state.current_df
        )
        state.logger.log_step_json_report(
            step = "reports",
            report = {
                "report": state.report.to_json(),
                "report_str": state.report_str
            }
        )
    auto_fill_card_json()
    log.info("[Dataset Change] Dataset changed. State reset and report regenerated.")
    st.rerun()
