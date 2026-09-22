"""
Helper functions for the Streamlit app
"""
import streamlit as st
import logging
import json
import pandas as pd
from pathlib import Path
from typeguard import typechecked

from components.patterns import get_patterns_html
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.load_data import load_dataset
from src.curatedata.utils.helpers import load_config, sort_patterns_by_occurrence
from src.curatedata.documentation.data_card import DataCard
from src.curatedata.app.core.local_node.data_card_editor import get_dataset_snapshot, get_description_statistics, get_data_fields
from src.curatedata.llm.search_patterns import search_patterns_in_dataset

log = logging.getLogger("streamlit_app")
config = load_config()

def init_card_json(state):
    """
    Initializes the JSON card in the state if it doesn't already exist.

    Args:
        state (dict): The current state of the application.
    """
    if "card_json" not in state:
        with open(config["paths"]["templates"]["card_json"], "r", encoding="utf-8") as f:
            state["card_json"] = json.load(f)

def auto_fill_card_json(state):
    """
    Fills JSON card fields that can be automatically generated based on the dataset
    and its profiling report.

    Args:
        state (dict): The current state of the application.
    """
    (
        state["card_json"]["dataset_overview"]
        ["dataset_snapshot"]
    ) = get_dataset_snapshot(state)
    (
        state["card_json"]["dataset_overview"]
        ["description_statistics"]["features"]
    ) = get_description_statistics(state)
    (
        state["card_json"]["example_of_data_points"]
        ["data_fields"]["fields"]
    ) = get_data_fields(state)

def handle_card_json_upload(state):
    """
    Handles the uploaded JSON for the data card, updating the state and rerunning the app.

    Args:
        state (dict): The current state of the application.
    """
    log.info("[Data Card JSON Upload] Handling uploaded JSON for data card.")
    try:
        auto_fill_card_json(state)
        log.info("[Data Card JSON Upload] State updated with uploaded JSON. Rerunning app.")
        st.rerun()
    except Exception as e:
        log.error("[Data Card JSON Upload] Error processing uploaded JSON: %s", str(e))
        st.error("There was an error processing the uploaded JSON. Please ensure it "
                 "is in the correct format and try again.")

@typechecked
def handle_dataset_rollback(version_num: int, state):
    """
    Handles the rollback of the dataset to a previous version,
    updating the state and rerunning the app.

    Args:
        version_num (int): The version number to rollback to.
        state (dict): The current state of the application.
    """
    log.info("[Dataset Rollback] Rolling back to previous dataset version.")
    state.pop("undetected_patterns", None)
    state.pop("context_report", None)
    state.pop("method_chosen_and_params", None)
    state["dataset"] = state["logger"].load_dataset_version(version_num)
    #### TEMP Solution (Idealmente davamos load do report da versão correspondente)
    report, state["report_str"] = get_ydataprofiling_report_summary(
        state["dataset"],
        schema = {
            key: "categorical" if col["type"] in ["Categorical", "Binary"]
                else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                else "unsupported"
            for key, col in state["columns"].items()
        }
    )
    state["report"] = report.get_description()
    sensitive_report, state["sensitive_report_str"] = get_ydataprofiling_report_summary(
        state["dataset"],
        schema = {
            key: "categorical" if col["type"] in ["Categorical", "Binary"]
                else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                else "unsupported"
            for key, col in state["columns"].items()
        },
        sensitive=True
    )
    state["sensitive_report"] = sensitive_report.get_description()
    #####
    try:
        state["problems_report"] = state["logger"].load_problems_report_version(version_num)
    except Exception as e:
        log.warning(
            "[Dataset Rollback] Could not load problems report for version %d: %s", \
            version_num, str(e)
        )
    auto_fill_card_json(state)
    log.info("[Dataset Rollback] Rolled back to previous dataset version. State updated.")
    st.rerun()

@typechecked
def handle_dataset_change(
    state,
    reset_report: bool = True,
    dataset_changed: bool = True
):
    """
    Handles changes to the dataset, resetting relevant state variables 
    and regenerating reports if necessary.

    Args:
        state (dict): The current state of the application.
        reset_report (bool): Whether to reset and regenerate the report. Defaults to True.
        dataset_changed (bool): Whether the dataset has changed. Defaults to True.
    """
    log.info("[Dataset Change] Dataset change detected. Resetting state and regenerating report.")
    state["changed"] = dataset_changed
    state.pop("undetected_patterns", None)
    state.pop("undetected_selections", None)
    state.pop("context_report", None)
    state.pop("problems_report", None)
    state.pop("method_chosen_and_params", None)
    state.pop("imputed_df", None)
    state.pop("oversampled_df", None)
    state.pop("generated_samples", None)
    if reset_report:
        state.pop("report", None)
        state.pop("report_str", None)
        state.pop("sensitive_report", None)
        state.pop("sensitive_report_str", None)
        report, state["report_str"] = get_ydataprofiling_report_summary(
            state["dataset"],
            schema = {
                key: "categorical" if col["type"] in ["Categorical", "Binary"]
                    else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                    else "unsupported"
                for key, col in state["columns"].items()
            }
        )
        state["report"] = report.get_description()
        sensitive_report, state["sensitive_report_str"] = get_ydataprofiling_report_summary(
            state["dataset"],
            schema = {
                key: "categorical" if col["type"] in ["Categorical", "Binary"]
                    else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                    else "unsupported"
                for key, col in state["columns"].items()
            },
            sensitive=True
        )
        state["sensitive_report"] = sensitive_report.get_description()
        state["logger"].log_step_json_report(
            step = "reports",
            report = {
                "report": state["report"].__dict__,
                "report_str": state["report_str"],
                "sensitive_report": state["sensitive_report"].__dict__,
                "sensitive_report_str": state["sensitive_report_str"]
            }
        )
    auto_fill_card_json(state)
    log.info("[Dataset Change] Dataset changed. State reset and report regenerated.")
    st.rerun()

def make_dictionary_for_custom_transformation():
    """
    Returns for a dictionary for custom transformations.
    Includes the fields from Data Card Playbook template.
    """
    return {
        "summary": "",
        "fields": [],
        "methods": {
            "summary": "",
            "platforms": []
        },
        "comparative": {
            "summary": "",
            "table": [
            {
                "field": "",
                "before": "",
                "after": ""
            }
            ],
            "caption": "",
            "notes": ""
        },
        "risks": {
            "summary":"",
            "list": []
        },
        "human_oversight": "",
        "additional_considerations": ""
    }

def reset_dataset(state):
    """
    Resets the dataset to its previous version, updating the state and logging the transformation.

    Args:
        state (dict): The current state of the application.
    """
    state["logger"].dataset_version -= 1
    state["dataset"] = state["logger"].load_dataset_version(state["logger"].dataset_version)
    state["changed"] = False
    state["logger"].log_transformation(
            operation = "Dataset Rollback",
            reason = "User Triggered"
        )
    handle_dataset_rollback(state["logger"].dataset_version,state)

@typechecked
def upload_dataset(
        local_node: dict,
        node_id: str
    ):
    """
    Handles the dataset upload process, including file selection, loading,
    and updating the local node state.

    Args:
        local_node (dict): The local node's state dictionary.
        node_id (str): The unique identifier for the node.
    """
    col1, col2 = st.columns([0.8,0.2])

    with col1:
        uploaded = st.file_uploader(
            "Select a Dataset",
            type=["csv", "json", "jsonl", "dta", "tsv", "xlsx", "xls",
                "parquet", "hdf", "h5", "sas7bdat", "xpt", "pkl", "pickle"],
            key=f"dataset_upload_{node_id}"
        )

    with col2:
        st.write("")
        st.write("")
        if st.button(
            "Load Dataset",
            key=f"load_dataset_{node_id}",
            type='secondary',
            width="stretch"
        ) and uploaded:
            local_node["dataset"] = load_dataset(uploaded)
            init_card_json(local_node)
            local_node["card_json"]["summary"]["dataset_name"] = local_node["dataset_name"]
            local_node["card_json"]["summary"]["dataset_description"] = local_node["context"]
            report, local_node["report_str"] = get_ydataprofiling_report_summary(
                local_node["dataset"],
                schema = {
                    key: "categorical" if col["type"] in ["Categorical", "Binary"]
                        else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                        else "unsupported"
                    for key, col in local_node["columns"].items()
                }
            )
            local_node["report"] = report.get_description()
            sensitive_report, local_node["sensitive_report_str"]=get_ydataprofiling_report_summary(
                local_node["dataset"],
                schema = {
                    key: "categorical" if col["type"] in ["Categorical", "Binary"]
                        else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                        else "unsupported"
                    for key, col in local_node["columns"].items()
                },
                sensitive=True
            )
            local_node["sensitive_report"] = sensitive_report.get_description()
            local_node["logger"].set_active_dataset(uploaded.getvalue(), Path(uploaded.name).stem)
            local_node["logger"].save_dataset_version(
                df = local_node["dataset"],
                label = "Initial Version"
            )
            local_node["card"] = DataCard(
                dataset_name=local_node["dataset_name"]+f"_{node_id}",
                save_path=local_node["logger"].get_current_dataset_save_dir()
            )
            local_node["is_setup"] = True

            local_node["logger"].log.info(
                "[Node %s][Dataset Upload] Dataset loaded with shape: %s.",
                node_id,
                str(local_node["dataset"].shape)
            )

@typechecked
def find_samples_in_patterns(patterns: list[dict], df: pd.DataFrame) -> tuple[int, int]:
    """
    Function to find the number of samples in a dataset that match the given patterns, as well as
    the number of samples not matching any pattern.

    Args:
        patterns (list[dict]): A list of patterns to match against the dataset.
        df (pd.DataFrame): The dataset in which to search for matching samples.
    Returns:
        tuple[int, int]: A tuple containing the number of samples matching the patterns and the \
                         number of samples not matching any pattern.
    """
    overall_mask = pd.Series(False, index=df.index)
    for pattern in patterns:
        mask = pd.Series(True, index=df.index)
        eps = 1e-6

        for feature_name, feature_values in pattern["features"].items():
            if feature_values is None:
                mask &= df[feature_name].isna()
            elif isinstance(feature_values, list):
                mask &= df[feature_name].astype(str).isin([str(v) for v in feature_values])
            elif isinstance(feature_values, dict) \
                and "min" in feature_values and "max" in feature_values:
                mask = mask & (
                        (df[feature_name] >= feature_values["min"] - eps) &
                        (df[feature_name] <= feature_values["max"] + eps)
                    )
            else:
                mask &= df[feature_name].astype(str) == str(feature_values)
            mask &= mask.fillna(False)
        overall_mask |= mask
    samples_in_a_pattern = overall_mask.sum()
    samples_not_in_patterns = len(df) - samples_in_a_pattern
    return int(samples_in_a_pattern), int(samples_not_in_patterns)

@typechecked
def _format_context_checking(context_checking_results: list[dict]) -> None:
    sorted_items = sort_patterns_by_occurrence(context_checking_results)

    found = [item for item in sorted_items if item["matching_rows"]]
    not_found = [item for item in sorted_items if not item["matching_rows"]]

    counter = 0
    for group_title, group in [("Found Patterns", found), ("Not Found Patterns", not_found)]:
        if not group:
            continue

        st.markdown(f"### {group_title}")

        for pattern in group:
            with st.expander(pattern["description"], expanded=True):

                html_col, btn_col2 = st.columns([0.9, 0.1])
                with btn_col2:
                    if st.button(
                        "✖ Remove",
                        key=f"remove_aditional_data_{counter}",
                        help="Remove samples matching this pattern",
                        disabled=not pattern["matching_rows"],
                        width="stretch"
                    ):
                        st.session_state[f"remove_{counter}"] = True
                        pass
                with html_col:
                    st.markdown(
                        get_patterns_html(pattern, after_search=True),
                        unsafe_allow_html=True
                    )

            if st.session_state.get(f"remove_{counter}", False):
                col1, col2 = st.columns(2)
                with col1:
                    if st.button(
                        "Yes, remove samples",
                        type="primary",
                        width="stretch",
                        key=f"confirm_remove_{counter}"
                    ):
                        mask = pd.Series(True, index=st.session_state.new_df.index)
                        eps = 1e-6

                        for feature_name, feature_values in pattern["features"].items():
                            if feature_values is None:
                                mask &= st.session_state.new_df[feature_name].isna()
                            elif isinstance(feature_values, list):
                                mask &= st.session_state.new_df[feature_name].astype(str).isin(
                                    [str(v) for v in feature_values]
                                )
                            elif isinstance(feature_values, dict) \
                                and "min" in feature_values and "max" in feature_values:
                                mask = mask & (
                                        (st.session_state.new_df[feature_name] >= feature_values["min"] - eps) &
                                        (st.session_state.new_df[feature_name] <= feature_values["max"] + eps)
                                    )
                            else:
                                mask &= st.session_state.new_df[feature_name].astype(str) == str(feature_values)
                            mask &= mask.fillna(False)
                        st.session_state.new_df.drop(
                            index=st.session_state.new_df[mask].index,
                            inplace=True
                        )
                        st.session_state.pop(f"remove_{counter}", None)
                with col2:
                    if st.button(
                        "No, keep samples",
                        type="secondary",
                        width="stretch",
                        key=f"cancel_remove_{counter}"
                    ):
                        st.session_state.pop(f"remove_{counter}", None)
            counter+=1

@st.dialog("📂 Upload Additional Data", width="large")
def upload_extra_data(state):
    """
    Dialog for uploading additional data to a local node.
    It allows the user to upload a dataset, view an overview of the data, 
    and see its pattern distribution before deciding whether the data should or not be added.

    Args:
        state (dict): The current state of the application.
    """
    st.markdown("#### Upload Additional Dataset")

    uploaded = st.file_uploader(
        "Upload Data",
        type=["csv", "json", "jsonl", "dta", "tsv", "xlsx", "xls",
        "parquet", "hdf", "h5", "sas7bdat", "xpt", "pkl", "pickle"],
        key="data_uploader",
    )

    if uploaded:
        log.info(
            "[Uploading] Data uploaded: %s.",
            uploaded.name
        )
        if "new_df" not in st.session_state:
            st.session_state.new_df = load_dataset(uploaded)

        st.markdown("**Data overview:**")

        samples_in_patterns, samples_not_in_patterns = find_samples_in_patterns(
            state["patterns"]["patterns"],
            st.session_state.new_df
        )

        data_overview = {
            "Metrics": ["Features", "Samples", "Missing Cells", "Missing Cells (%)",
                        "Duplicate Samples", "Duplicate Samples (%)", "Samples in patterns",
                         "Samples not in patterns"],
            "Values": [st.session_state.new_df.shape[1], st.session_state.new_df.shape[0],
                       st.session_state.new_df.isna().sum().sum(),
                       round(st.session_state.new_df.isna().mean().mean() * 100, 2),
                       st.session_state.new_df.duplicated().sum(),
                       round(st.session_state.new_df.duplicated().mean() * 100, 2),
                       samples_in_patterns,samples_not_in_patterns]
        }

        st.dataframe(data_overview, hide_index=True)


        st.markdown("**Pattern distribution of the new dataset:**")

        st.session_state.new_context_report = search_patterns_in_dataset(
            state["patterns"]["patterns"],
            st.session_state.new_df
        )

        _format_context_checking(
            context_checking_results=st.session_state.new_context_report
        )

        col1, col2 = st.columns(2)

        if col1.button("Add data to existing dataset", type="primary", width="stretch"):
            state["dataset"] = pd.concat(
                [state["dataset"], st.session_state.new_df],
                ignore_index=True
            )
            state["logger"].set_active_dataset(
                uploaded.getvalue(),
                state["card_json"]["summary"]["dataset_name"]
            )
            state["logger"].save_dataset_version(
                    df = state["dataset"],
                    label = "Version with additional data"
                )
            st.session_state.pop("new_df", None)
            st.session_state.pop("new_context_report", None)
            st.session_state.pending_toast.append(
                {
                    "text": "Data added to existing dataset.",
                    "icon": "✅"
                }
            )
            handle_dataset_change(
                state=state,
                reset_report=True,
                dataset_changed=True
            )
        elif col2.button("Cancel", type="secondary", width="stretch"):
            st.session_state.pop("new_df", None)
            st.session_state.pop("new_context_report", None)
            st.rerun()

@st.dialog("Missing Pattern Generation", width="medium")
def missing_pattern_modal(node, pattern: dict, notification: dict = None):
    """
    Dialog for generating samples following the restrictions of a pattern.

    Args:
        node (object): The node object where the samples are needed.
        pattern (dict): The pattern dictionary containing the restrictions for sample generation.
        notification (dict | None): The notification dictionary containing information about the\
                                     missing pattern.
    """
    if "gen_phase" not in st.session_state:
        if notification is not None:
            n_samples = notification["num_samples"]
        else:
            n_samples = st.number_input("Number of samples to create", min_value=1)
        st.session_state.sample_list = None
        col1, col2 = st.columns(2)
        with col1:
            if st.button(
                "Use samples from neighbouring nodes (if available)",
                width="stretch",
                type="primary"
            ):
                st.session_state.sample_list = node.get_samples_from_neighbouring_nodes(
                    pattern,
                    n_samples
                )
                if len(st.session_state.sample_list) < n_samples:
                    st.warning(
                        f"Only {len(st.session_state.sample_list)} samples " +
                        "found from neighbouring nodes, " +
                        f"which is less than the {n_samples} samples requested. " +
                        "The remaining samples will be generated with the LLM."
                    )
                    n_samples_to_generate = n_samples - len(st.session_state.sample_list)
                    if n_samples_to_generate > 0:
                        # Since LLMs have a limit on context, we generate in batches
                        while len(st.session_state.sample_list) < n_samples:
                            with st.spinner(
                                ("Generating remaining samples " +
                                f"with LLM... ({n_samples_to_generate} left)")
                            ):
                                gen_samples_n = min(n_samples_to_generate, 50)
                                generated_samples = node.generate_samples(pattern, gen_samples_n)
                                n_samples_to_generate -= len(generated_samples)
                                st.session_state.sample_list = pd.concat(
                                    [st.session_state.sample_list, generated_samples],
                                    ignore_index=True
                                )
                        st.session_state.gen_phase = "generated"
                else:
                    st.session_state.gen_phase = "generated"
        with col2:
            if st.button(
                "Generate samples with LLM",
                width="stretch",
                type="secondary"
            ):
                st.session_state.sample_list = pd.DataFrame()
                n_samples_to_generate = n_samples
                while len(st.session_state.sample_list) < n_samples:
                    with st.spinner(
                        ("Generating samples " +
                        f"with LLM... ({n_samples_to_generate} left)")
                    ):
                        gen_samples_n = min(n_samples_to_generate, 50)
                        generated_samples = node.generate_samples(pattern, gen_samples_n)
                        n_samples_to_generate -= len(generated_samples)
                        st.session_state.sample_list = pd.concat(
                            [st.session_state.sample_list, generated_samples],
                            ignore_index=True
                        )
                st.session_state.gen_phase = "generated"
    if "gen_phase" in st.session_state and st.session_state["gen_phase"] == "generated":
        if st.session_state.sample_list is not None and len(st.session_state.sample_list) > 0:
            st.success(
                (f"Successfully generated {len(st.session_state.sample_list)} " +
                 f"samples for pattern '{pattern['description']}'.")
            )
            st.dataframe(st.session_state.sample_list, hide_index=True, width='stretch')
            if st.button(
                "Add generated samples to dataset",
                width="stretch",
                type="primary"
            ):
                if notification is not None:
                    node.state["notifications"].remove(notification)
                node.state["dataset"] = pd.concat(
                    [node.state["dataset"], st.session_state.sample_list],
                    ignore_index=True
                )
                st.session_state.pop("gen_phase", None)
                st.session_state.pop("sample_list", None)
                handle_dataset_change(node.state, True, True)
            if st.button(
                "Discard generated samples",
                width="stretch",
                type="secondary"
            ):
                st.session_state.pop("gen_phase", None)

@st.dialog("Delete Session Information", width="medium")
def reset_state():
    """
    Resets the state of the application, including deleting all logs and datasets.
    """
    col1, col2 = st.columns(2)
    with col1:
        if st.button(
            "Yes, delete information",
            type="primary",
            width="stretch"
        ):
            logging.shutdown()
            st.session_state.central_node.state["general_logger"].delete_run()
            for node in st.session_state.central_node.get_regional_nodes():
                for local_node in node.get_local_nodes():
                    local_node.state["logger"].delete_run()
            st.session_state.central_node.state["logger"].delete_session()
            st.session_state.clear()
            st.session_state.pending_toast = []
            st.session_state.pending_toast.append(
                {
                    "text": "State reset successfully.",
                    "icon": "✅"
                }
            )
            st.rerun()
    with col2:
        if st.button(
            "No, cancel",
            type="secondary",
            width="stretch"
        ):
            st.rerun()
