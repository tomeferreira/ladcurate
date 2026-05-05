"""
Streamlit function to setup the simulated federated learning environment.
"""
import streamlit as st
import logging
import json
from pathlib import Path

from src.curatedata.utils.load_data import load_dataset
from src.curatedata.utils.helpers import load_config
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.loggers.loggers import FederatedSession
from src.curatedata.documentation.data_card import DataCard

config = load_config()
log = logging.getLogger("streamlit_app")

def _init_card_json(node):
    if "card_json" not in node:
        with open(config["paths"]["templates"]["card_json"], "r", encoding="utf-8") as f:
            node["card_json"] = json.load(f)

def setup_simulated_federated():

    if "simulation_setup" not in st.session_state:
        st.session_state.simulation_setup = {
            "regional_nodes": [],
            "logger": FederatedSession()
        }
        st.session_state.simulation_setup["general_logger"] = (
            st.session_state.simulation_setup["logger"].create_node_logger(node_id="")
        )

    st.header("Problem Context")

    st.session_state.simulation_setup["dataset_name"] = st.text_input(
        "Problem / Dataset Name",
        value=st.session_state.simulation_setup.get("dataset_name", ""),
        placeholder="What is the problem or dataset that this simulation will be based on?"
    )

    st.session_state.simulation_setup["context"] = st.text_area(
        "Description / Context",
        value=st.session_state.simulation_setup.get("context", ""),
        placeholder="Describe the context of this simulation..."
    )

    if "columns" not in st.session_state.simulation_setup:
        # st.session_state.simulation_setup["columns"] = []
        st.session_state.simulation_setup["columns"] = [
            {
                "name": "Attribute1",
                "type": "Categorical",
                "description": "Status of existing checking account",
                "categories": "A11 - less than 0 DM, A12 - between 0 and 200 DM, A13 - 200 DM or more, A14 - no checking account",
                "id": 0
            },
            {
                "name": "Attribute2",
                "type": "Continuous Integer",
                "description": "Duration in months",
                "id": 1
            },
            {
                "name": "Attribute3",
                "type": "Categorical",
                "description": "Credit history",
                "categories": "A30 - no credits taken or all credits paid back duly, A31 - all credits at this bank paid back duly, A32 - existing credits paid back duly till now, A33 - delay in paying off in the past, A34 - critical account or other credits existing not at this bank",
                "id": 2
            },
            {
                "name": "Attribute4",
                "type": "Categorical",
                "description": "Purpose of the credit",
                "categories": "A40 - car (new), A41 - car (used), A42 - furniture/equipment, A43 - radio/television, A44 - domestic appliances, A45 - repairs, A46 - education, A48 - retraining, A49 - business, A410 - others",
                "id": 3
            },
            {
                "name": "Attribute5",
                "type": "Continuous Integer",
                "description": "Credit amount",
                "id": 4
            },
            {
                "name": "Attribute6",
                "type": "Categorical",
                "description": "Savings account or bonds",
                "categories": "A61 - less than 100 DM, A62 - between 100 and 500 DM, A63 - between 500 and 1000 DM, A64 - 1000 DM or more, A65 - unknown or no savings account",
                "id": 5
            },
            {
                "name": "Attribute7",
                "type": "Categorical",
                "description": "Present employment since",
                "categories": "A71 - unemployed, A72 - less than 1 year, A73 - between 1 and 4 years, A74 - between 4 and 7 years, A75 - 7 years or more",
                "id": 6
            },
            {
                "name": "Attribute8",
                "type": "Continuous Integer",
                "description": "Installment rate as a percentage of disposable income",
                "id": 7
            },
            {
                "name": "Attribute9",
                "type": "Categorical",
                "description": "Personal status and sex",
                "categories": "A91 - male: divorced/separated, A92 - female: divorced/separated/married, A93 - male: single, A94 - male: married/widowed, A95 - female: single",
                "id": 8
            },
            {
                "name": "Attribute10",
                "type": "Categorical",
                "description": "Other debtors or guarantors",
                "categories": "A101 - none, A102 - co-applicant, A103 - guarantor",
                "id": 9
            },
            {
                "name": "Attribute11",
                "type": "Continuous Integer",
                "description": "Present residence since (years)",
                "id": 10
            },
            {
                "name": "Attribute12",
                "type": "Categorical",
                "description": "Property owned",
                "categories": "A121 - real estate, A122 - building society savings agreement or life insurance (if not real estate), A123 - car or other not in savings attribute (if not A121 or A122), A124 - unknown or no property",
                "id": 11
            },
            {
                "name": "Attribute13",
                "type": "Continuous Integer",
                "description": "Age in years",
                "id": 12
            },
            {
                "name": "Attribute14",
                "type": "Categorical",
                "description": "Other installment plans",
                "categories": "A141 - bank, A142 - stores, A143 - none",
                "id": 13
            },
            {
                "name": "Attribute15",
                "type": "Categorical",
                "description": "Housing situation",
                "categories": "A151 - rent, A152 - own, A153 - for free",
                "id": 14
            },
            {
                "name": "Attribute16",
                "type": "Continuous Integer",
                "description": "Number of existing credits at this bank",
                "id": 15
            },
            {
                "name": "Attribute17",
                "type": "Categorical",
                "description": "Job type",
                "categories": "A171 - unemployed or unskilled non-resident, A172 - unskilled resident, A173 - skilled employee or official, A174 - management or self-employed or highly qualified employee or officer",
                "id": 16
            },
            {
                "name": "Attribute18",
                "type": "Continuous Integer",
                "description": "Number of people liable to provide maintenance for",
                "id": 17
            },
            {
                "name": "Attribute19",
                "type": "Categorical",
                "description": "Telephone registration",
                "categories": "A191 - none, A192 - yes, registered under the customer's name",
                "id": 18
            },
            {
                "name": "Attribute20",
                "type": "Categorical",
                "description": "Foreign worker status",
                "categories": "A201 - yes, A202 - no",
                "id": 19
            },
            {
                "name": "class",
                "type": "Binary",
                "description": "Target label indicating credit risk",
                "categories": "1 - Good, 2 - Bad",
                "id": 20
            }
        ]

    with st.expander("Features", expanded=True):
        st.markdown(
            "Add the features that the datasets will contain. "
            "Additionally, provide a type, description and categories (when relevant)."
        )
        for col in st.session_state.simulation_setup["columns"]:
            with st.expander(f"Feature: {col['name']}", expanded=False):
                col["name"] = st.text_input(
                    "Feature Name",
                    value=col["name"],
                    key=f"feature_name_{col['id']}"
                )
                col["type"] = st.selectbox(
                    "Feature Type",
                    ["Categorical", "Binary", "Continuous Real", "Continuous Integer"],
                    index = ["Categorical", "Binary", "Continuous Real", "Continuous Integer"].index(col["type"]),
                    key=f"feature_type_{col['id']}"
                )
                col["description"] = st.text_input(
                    "Feature Description",
                    value=col.get("description", ""),
                    placeholder="Describe what this feature represents...",
                    key=f"feature_desc_{col['id']}"
                )

                if col["type"] in ["Categorical", "Binary"]:
                    col["categories"] = st.text_input(
                        "Feature Categories",
                        value=col.get("categories", ""),
                        placeholder="List the categories for this feature "
                                    "(e.g. 1=Healthy, 2=Patient)",
                        key=f"feature_cats_{col['id']}"
                    )
        if st.button("Add Feature", type='secondary', width="stretch"):
            st.session_state.simulation_setup["columns"].append(
                {
                    "name": f"Feature {len(st.session_state.simulation_setup['columns']) + 1}",
                    "type": "Categorical",
                    "description": "",
                    "categories": "",
                    "id": len(st.session_state.simulation_setup["columns"])
                }
            )
            st.rerun()

    st.header("Simulated Federated Learning Environment Setup")

    with st.expander("Regional Nodes", expanded=True):
        st.markdown(
            "Add nodes to the simulated environment."
        )

        reg_id = 0

        for reg_node in st.session_state.simulation_setup.get("regional_nodes", []):
            with st.expander(f"{reg_node["name"]}", expanded=False):
                reg_node["name"] = st.text_input(
                    "Regional Node Name",
                    value=reg_node["name"],
                    key=f"reg_name_{reg_node['id']}"
                )
                st.divider()

                st.markdown("Add local nodes to this regional node.")

                local_id = 0

                for local_node in reg_node.get(
                    "local_nodes",
                    []
                ):
                    node_id = f"reg_{reg_node['id']}_local_{local_node['id']}"
                    node_log = logging.getLogger(f"streamlit_app_{node_id}")
                    with st.expander(f"{local_node["name"]}", expanded=False):
                        local_node["name"] = st.text_input(
                            "Local Node Name",
                            value=local_node["name"],
                            key=f"local_name_{reg_node['id']}_{local_node['id']}"
                        )

                        st.markdown(
                            "This is a local node. You can add a dataset to this node."
                        )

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
                                _init_card_json(local_node)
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
                                node_log.info("[Node %s-%s][Uploading] Dataset loaded into DataFrame with shape: %s.",
                                        str(reg_node["id"]), str(local_node["id"]), str(local_node["dataset"].shape))

                    local_id += 1
                if st.button(
                    f"Add Local Node to {reg_node["name"]}",
                    type='secondary',
                    width="stretch"
                ):
                    reg_node["local_nodes"].append(
                        {
                            "name": f"Local Node {local_id + 1}",
                            "id": local_id,
                            "is_setup": False
                        }
                    )
                    st.rerun()
            reg_id += 1
        if st.button(
            "Add Regional Node",
            type='secondary',
            width="stretch"
        ):
            st.session_state.simulation_setup["regional_nodes"].append(
                {
                    "name": f"Regional Node {reg_id + 1}",
                    "id": reg_id,
                    "local_nodes": []
                }
            )
            st.rerun()

    if st.button("Finish Setup", type='primary', width="stretch"):
        st.session_state.setup_done = True
        log.info("[Setup] Simulated federated learning environment setup completed.")
        st.rerun()
