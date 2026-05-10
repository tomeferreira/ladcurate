"""
Streamlit function to setup the simulated federated learning environment.
"""
import streamlit as st
import logging
import pickle

from src.curatedata.utils.helpers import load_config
from src.curatedata.loggers.loggers import FederatedSession

from core.federated_sim import CentralNode
from helpers import upload_dataset

config = load_config()
log = logging.getLogger("streamlit_app")

def setup_environment():
    with st.expander("Regional Nodes", expanded=True):
        st.markdown(
            "Add nodes to the simulated environment."
        )

        for reg_node in st.session_state.central_node.get_regional_nodes():
            with st.expander(f"{reg_node.name}", expanded=False):
                col1, col2 = st.columns([0.8,0.2])
                with col1:
                    reg_node.name = st.text_input(
                        "Regional Node Name",
                        value=reg_node.name,
                        key=f"reg_name_{reg_node.id}"
                    )
                with col2:
                    st.write("")
                    if st.button(
                        f"Remove {reg_node.name}",
                        type='secondary',
                        width="stretch"
                    ):
                        st.session_state.central_node.remove_regional_node(reg_node.id)
                        st.rerun()
                st.divider()

                st.markdown("Add local nodes to this regional node.")

                for local_node in reg_node.get_local_nodes():
                    node_id = f"reg_{reg_node.id}_local_{local_node.id}"
                    node_log = logging.getLogger(f"streamlit_app_{node_id}")
                    with st.expander(f"{local_node.name}", expanded=False):
                        col1, col2 = st.columns([0.8,0.2])
                        with col1:
                            local_node.name = st.text_input(
                                "Local Node Name",
                                value=local_node.name,
                                key=f"local_name_{reg_node.id}_{local_node.id}"
                            )
                        with col2:
                            st.write("")
                            if st.button(
                                f"Remove {local_node.name}",
                                key=f"remove_local_{reg_node.id}_{local_node.id}",
                                type='secondary',
                                width="stretch"
                            ):
                                reg_node.remove_local_node(local_node.id)
                                st.rerun()
                        st.markdown(
                            "This is a local node. You can add a dataset to this node."
                        )

                        upload_dataset(local_node.state, node_id)
                        if "dataset" in local_node.state and local_node.state["dataset"] is not None:
                            node_log.info("[Node %s-%s][Uploading] Dataset loaded into DataFrame with shape: %s.",
                                        str(reg_node.id), str(local_node.id), str(local_node.state["dataset"].shape))

                if st.button(
                    f"Add Local Node to {reg_node.name}",
                    type='secondary',
                    width="stretch"
                ):
                    reg_node.add_local_node()
                    st.rerun()
        if st.button(
            "Add Regional Node",
            type='secondary',
            width="stretch"
        ):
            st.session_state.central_node.add_regional_node()
            st.rerun()

def setup_simulated_federated():

    if "central_node" not in st.session_state:
        st.session_state.central_node = CentralNode()
        st.session_state.central_node.state["logger"] = FederatedSession()
        st.session_state.central_node.state["general_logger"] = (
            st.session_state.central_node.state["logger"].create_node_logger(node_id="")
        )

    col1, col2 = st.columns([0.6, 0.4])
    with col1:
        st.header("Problem Context")
    with col2:
        sub_col1, sub_col2 = st.columns([0.5, 0.5])
        with sub_col1:
            st.file_uploader(
                "Import environment",
                type=["pkl"],
                key="env_importer",
                help="Upload a pickle file containing a CentralNode object to restore a previously exported environment.",
                width="stretch"
            )
        with sub_col2:
            st.write("")
            st.write("")
            if st.button("Import environment", type="secondary", width="stretch"):
                if "env_importer" in st.session_state and st.session_state.env_importer is not None:
                    try:
                        uploaded_file = st.session_state.env_importer
                        central_node = pickle.load(uploaded_file)
                        st.session_state.central_node = central_node

                        st.success("Environment imported successfully!")
                    except Exception as e:
                        st.error(f"Failed to import environment: {str(e)}")
                else:
                    st.error("Please upload a valid pickle file containing a CentralNode object.")

    st.session_state.central_node.state["dataset_name"] = st.text_input(
        "Problem / Dataset Name",
        value=st.session_state.central_node.state.get("dataset_name", ""),
        placeholder="What is the problem or dataset that this simulation will be based on?"
    )

    st.session_state.central_node.state["context"] = st.text_area(
        "Description / Context",
        value=st.session_state.central_node.state.get("context", ""),
        placeholder="Describe the context of this simulation..."
    )

    if "columns" not in st.session_state.central_node.state:
        st.session_state.central_node.state["columns"] = []

    with st.expander("Features", expanded=True):
        st.markdown(
            "Add the features that the datasets will contain. "
            "Additionally, provide a type, description and categories (when relevant)."
        )
        for col in st.session_state.central_node.state["columns"]:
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
            st.session_state.central_node.state["columns"].append(
                {
                    "name": f"Feature {len(st.session_state.central_node.state['columns']) + 1}",
                    "type": "Categorical",
                    "description": "",
                    "categories": "",
                    "id": len(st.session_state.central_node.state["columns"])
                }
            )
            st.rerun()

    col1, col2 = st.columns([0.6, 0.4])

    st.header("Simulated Federated Learning Environment Setup")

    st.info("This is only an initial setup, it will be possible to modify it later on.")

    setup_environment()

    if st.button("Finish Setup", type='primary', width="stretch"):
        st.session_state.setup_done = True
        log.info("[Setup] Simulated federated learning environment setup completed.")
        st.rerun()
