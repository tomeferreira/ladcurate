import streamlit as st
import pandas as pd
import logging

from src.curatedata.llm.create_samples import create_samples
from src.curatedata.utils.helpers import load_config
from src.curatedata.app.helpers import handle_dataset_change

config = load_config()
log = logging.getLogger("streamlit_app")

def format_feature(name, value):
    if value is None:
        return f"{name}: N/A"
    if isinstance(value, list):
        return f"{name}: {', '.join(str(v) for v in value)}"
    if isinstance(value, dict):
        return f"{name}: [{value['min']}, {value['max']}]"
    return f"{name}: {value}"

@st.dialog("Create samples", width="large")
def create_samples_modal(
        state,
        pattern: dict,
        node = None
    ):

    for feature in pattern["features"]:
        st.markdown(f"#### {feature}")
        st.markdown(format_feature(feature, pattern["features"][feature]))

    num_samples = st.number_input(
        "Number of samples to create",
        min_value=1,
        max_value=1000
    )

    if st.button("Create Samples"):
        log.info("Creating %s samples for pattern: %s", num_samples, pattern["description"])
        if num_samples is None:
            st.error("Please enter a number of samples.")
            return
        with st.spinner("Creating samples..."):
            if node:
                st.info("Trying to generate using other nodes' information...")
                state["generated_samples"] = node.generate_samples(pattern, num_samples)
            if node is None or not state["generated_samples"] or len(state["generated_samples"]) < num_samples:
                existing = state.get("generated_samples") or []
                new_samples_needed = num_samples - len(existing)
                generated_samples = create_samples(
                    llm_model=config["llm_agents"]["generate_samples"],
                    dataset_name=state["card_json"]["summary"]["dataset_name"],
                    pattern=pattern,
                    context={
                            "Context": state["card_json"]["summary"]["dataset_description"],
                            "Features": state["context_features"]
                        },
                    report=state["report_str"],
                    columns=state["dataset"].columns.tolist(),
                    num_samples=new_samples_needed,
                    logger=state["logger"],
                    temperature=0,
                    verbose=False,
                    max_retries=5
                )
                if node and state["generated_samples"] is not None:
                    state["generated_samples"] = pd.concat([state["generated_samples"], generated_samples], ignore_index=True)
                else:
                    state["generated_samples"] = generated_samples
        log.info("Created samples:\n%s", state["generated_samples"])

    if "generated_samples" in state and state["generated_samples"] is not None and \
    not state["generated_samples"].empty:
        st.markdown("#### Created Samples")
        st.dataframe(state["generated_samples"])
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Accept Samples"):
                with st.spinner("Adding samples to dataset..."):
                    log.info("Accepting samples and adding to dataset.")
                    state["dataset"] = pd.concat([state["dataset"], state["generated_samples"]], ignore_index=True)
                st.dataframe(state["dataset"])
                st.success(f"Added {len(state["generated_samples"])} samples to the dataset.")
                state.pop("generated_samples", None)
                state["logger"].save_dataset_version(state["dataset"], "after_adding_samples")
                log.info("Logged new dataset version after adding samples.")
                handle_dataset_change(state, reset_report=True)
        with col2:
            if st.button("Reject Samples"):
                log.info("Rejected generated samples for pattern: %s", pattern["description"])
                state.pop("generated_samples", None)
                st.info("Samples rejected.")
                st.rerun()

