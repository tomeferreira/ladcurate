import streamlit as st
import logging
import json
from pathlib import Path

from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.load_data import load_dataset
from src.curatedata.utils.helpers import load_config
from src.curatedata.documentation.data_card import DataCard
from core.data_card_editor import get_dataset_snapshot, get_description_statistics, get_data_fields

log = logging.getLogger("streamlit_app")
config = load_config()

def init_card_json(state = st.session_state):
    if "card_json" not in state:
        with open(config["paths"]["templates"]["card_json"], "r", encoding="utf-8") as f:
            state["card_json"] = json.load(f)

def auto_fill_card_json(state = st.session_state):
    state["card_json"]["dataset_overview"]["dataset_snapshot"] = get_dataset_snapshot(state)
    state["card_json"]["dataset_overview"]["description_statistics"]["features"] = get_description_statistics(state)
    state["card_json"]["example_of_data_points"]["data_fields"]["fields"] = get_data_fields(state)

def handle_card_json_upload(state = st.session_state):
    log.info("[Data Card JSON Upload] Handling uploaded JSON for data card.")
    try:
        auto_fill_card_json(state)
        log.info("[Data Card JSON Upload] State updated with uploaded JSON. Rerunning app.")
        st.rerun()
    except Exception as e:
        log.error("[Data Card JSON Upload] Error processing uploaded JSON: %s", str(e))
        st.error("There was an error processing the uploaded JSON. Please ensure it "
                 "is in the correct format and try again.")

def handle_dataset_rollback(version_num: int, state = st.session_state):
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
    #####
    state["problems_report"] = state["logger"].load_problems_report_version(version_num)
    auto_fill_card_json(state)
    log.info("[Dataset Rollback] Rolled back to previous dataset version. State updated.")
    st.rerun()

def handle_dataset_change(
    state = st.session_state,
    reset_report: bool = True,
    dataset_changed: bool = True
):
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
        state["logger"].log_step_json_report(
            step = "reports",
            report = {
                "report": state["report"].__dict__,
                "report_str": state["report_str"]
            }
        )
    auto_fill_card_json(state)
    log.info("[Dataset Change] Dataset changed. State reset and report regenerated.")
    st.rerun()

def make_dictionary_for_custom_transformation():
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

def reset_dataset(state = st.session_state):
    state["dataset"] = state["logger"].load_dataset_version(1)
    state["changed"] = False
    state["logger"].log_transformation(
            operation = "Dataset Reset",
            reason = "User Triggered"
        )
    # Por agora fica sempre para o 1º, depois posso alterar
    handle_dataset_rollback(1)

def upload_dataset(reg_node: dict, local_node: dict, node_id: int):
    col1, col2 = st.columns([0.8,0.2])

    with col1:
        uploaded = st.file_uploader(
            "Select a Dataset",
            type=["csv", "json", "jsonl", "dta", "tsv", "xlsx", "xls",
                "parquet", "hdf", "h5", "sas7bdat", "xpt", "pkl", "pickle"],
            key=f"dataset_upload_{reg_node['id']}_{local_node['id']}"
        )

    with col2:
        st.write("")
        st.write("")
        if st.button(
            "Load Dataset",
            key=f"load_dataset_{reg_node['id']}_{local_node['id']}",
            type='secondary',
            width="stretch"
        ) and uploaded:
            local_node["dataset_name"] = st.session_state.simulation_setup["dataset_name"]
            local_node["context"] = st.session_state.simulation_setup["context"]
            local_node["dataset"] = load_dataset(uploaded)
            local_node["columns"] = {
                col["name"]: {
                    "type": col["type"],
                    "description": col["description"],
                    "categories": col["categories"] if col["type"] in ["Categorical", "Binary"] else None
                }
                for col in st.session_state.simulation_setup["columns"]
            }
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
            local_node["logger"] = st.session_state.simulation_setup["logger"].create_node_logger(
                node_id = node_id
            )
            local_node["logger"].set_active_dataset(uploaded.getvalue(), Path(uploaded.name).stem)
            local_node["logger"].save_dataset_version(
                df = local_node["dataset"],
                label = "Initial Version"
            )
            local_node["card"] = DataCard(
                dataset_name=local_node["dataset_name"]+f"_{reg_node["name"]}_{local_node['name']}",
                save_path=local_node["logger"].get_current_dataset_save_dir()
            )
            local_node["is_setup"] = True
