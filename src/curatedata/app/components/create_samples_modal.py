"""
Module for the "Create Samples" modal dialog in the Streamlit application.
"""
import streamlit as st
import pandas as pd
import logging
from typeguard import typechecked

from src.curatedata.llm.create_samples import create_samples
from src.curatedata.utils.helpers import load_config
from src.curatedata.app.helpers import handle_dataset_change

config = load_config()
log = logging.getLogger("streamlit_app")

@typechecked
def format_feature_value(value) -> str:
    """
    Helpers function to format feature values for display in the modal dialog.

    Args:
        value: The feature value to format, which can be of various types.
    Returns:
        str: A string representation of the feature value, formatted for display.
    """
    if value is None:
        return "N/A"
    if isinstance(value, list):
        return ', '.join(str(v) for v in value)
    if isinstance(value, dict):
        return f"[{value['min']}, {value['max']}]"
    return str(value)

@st.dialog("Create samples", width="large")
def create_samples_modal(state, pattern: dict, node=None):
    """
    Creates a modal dialog for generating samples based on a given pattern.
    The modal allows users to specify the number of samples to create, and generates them using \
    an LLM.

    Args:
        state (dict): The current state of the application, containing dataset \
                      and other relevant information.
        pattern (dict): A dictionary representing the pattern for which samples \
                        are to be generated.
        node (optional): An optional node object that can be used to retrieve \
                         samples from neighboring nodes (this is what is used in the\
                         platform, other mode left as it was the original version).
    """
    ss = st.session_state
    if "modal_stage" not in ss:
        ss.modal_stage = "idle"
    if "modal_neighbour_samples" not in ss:
        ss.modal_neighbour_samples = None

    data = {
        "Feature": list(pattern["features"].keys()),
        "Value": [format_feature_value(v) for v in pattern["features"].values()]
    }
    st.dataframe(pd.DataFrame(data), hide_index=True, width='stretch')
    num_samples = st.number_input("Number of samples to create", min_value=1)

    # --- Stage: idle ---
    if ss.modal_stage == "idle":
        if st.button("Create Samples", width="stretch"):
            ss.modal_stage = "generating"
            ss.modal_num_samples = num_samples

    # --- Stage: generating (LLM) ---
    if ss.modal_stage == "generating":
        if node:
            with st.spinner("Creating samples..."):
                new_samples = node.generate_samples(pattern, ss.modal_num_samples)
            state["generated_samples"] = new_samples
        else:
            with st.spinner("Creating samples..."):
                state["generated_samples"] = create_samples(
                    llm_model=config["llm_agents"]["generate_samples"],
                    dataset_name=state["card_json"]["summary"]["dataset_name"],
                    pattern=pattern,
                    context={
                        "Context": state["card_json"]["summary"]["dataset_description"],
                        "Features": state["context_features"]
                    },
                    report=state["report_str"],
                    columns=state["dataset"].columns.tolist(),
                    num_samples=ss.modal_num_samples,
                    logger=state["logger"],
                    temperature=1,
                    verbose=False,
                    max_retries=5
                )
        ss.modal_stage = "done"
        log.info("Created samples:\n%s", state["generated_samples"])

    # --- Stage: done (show results) ---
    if ss.modal_stage == "done" \
    and state.get("generated_samples") is not None and \
    not state["generated_samples"].empty:
        st.markdown("#### Created Samples")
        st.dataframe(state["generated_samples"])
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Accept Samples", width="stretch"):
                with st.spinner("Adding samples to dataset..."):
                    state["dataset"] = pd.concat(
                        [state["dataset"],
                        state["generated_samples"]],
                        ignore_index=True
                    )
                st.success(f"Added {len(state['generated_samples'])} samples to the dataset.")
                state.pop("generated_samples", None)
                ss.modal_stage = "idle"
                state["logger"].save_dataset_version(state["dataset"], "after_adding_samples")
                log.info("Logged new dataset version after adding samples.")
                handle_dataset_change(state, reset_report=True)
        with col2:
            if st.button("Reject Samples", width="stretch"):
                log.info("Rejected generated samples for pattern: %s", pattern["description"])
                state.pop("generated_samples", None)
                ss.modal_stage = "idle"
                st.info("Samples rejected.")
