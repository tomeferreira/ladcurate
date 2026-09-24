"""
Streamlit functions to setup the simulated federated learning environment.
"""
import streamlit as st

from src.curatedata.utils.helpers import load_config
from src.curatedata.loggers.loggers import FederatedSession
from src.curatedata.app.core.central_node.central_node import CentralNode
from src.curatedata.app.core.helpers import import_env
from src.curatedata.app.helpers import upload_dataset

config = load_config()

def setup_environment():
    """
    Function responsible for the setup of the simulated federated environment.

    This is only accessed at the beginning of the application and in the central node.
    """
    with st.expander("Regional Nodes", expanded=True):
        for reg_node in st.session_state.central_node.get_regional_nodes():
            with st.expander(f"{reg_node.get_name()}", expanded=False):
                col1, col2 = st.columns([0.8,0.2])
                with col1:
                    name = st.text_input(
                        "Regional Node Name",
                        value=reg_node.get_name(),
                        key=f"reg_name_{reg_node.get_id()}"
                    )
                    reg_node.set_name(name)
                with col2:
                    st.write("")
                    if st.button(
                        f"Remove {reg_node.get_name()}",
                        type='secondary',
                        width="stretch"
                    ):
                        st.session_state.central_node.remove_regional_node(reg_node.get_id())
                        st.rerun()
                st.divider()

                for local_node in reg_node.get_local_nodes():
                    node_id = f"reg_{reg_node.get_id()}_local_{local_node.get_id()}"
                    with st.expander(f"{local_node.get_name()}", expanded=False):
                        col1, col2 = st.columns([0.8,0.2])
                        with col1:
                            local_name = st.text_input(
                                "Local Node Name",
                                value=local_node.get_name(),
                                key=f"local_name_{reg_node.get_id()}_{local_node.get_id()}"
                            )
                            local_node.set_name(local_name)
                        with col2:
                            st.write("")
                            if st.button(
                                f"Remove {local_node.get_name()}",
                                key=f"remove_local_{reg_node.get_id()}_{local_node.get_id()}",
                                type='secondary',
                                width="stretch"
                            ):
                                reg_node.remove_local_node(local_node.get_id())
                                st.rerun()

                        upload_dataset(local_node.state, node_id)

                if st.button(
                    f"Add Local Node to {reg_node.get_name()}",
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
    """
    Function responsible for the initial setup of the simulated federated learning environment.

    This is only accessed at the beggining of the application.
    """

    if "central_node" not in st.session_state:
        st.session_state.central_node = CentralNode()
    if "logger" not in st.session_state.central_node.state:
        st.session_state.central_node.state["logger"] = FederatedSession()
        st.session_state.central_node.state["general_logger"] = (
            st.session_state.central_node.state["logger"].create_node_logger(node_id="")
        )
        st.session_state.central_node.state["general_logger"].log.info(
            "[Setup] Starting simulated federated learning environment setup."
        )
    log = st.session_state.central_node.state["general_logger"].log

    col1, col2 = st.columns([0.6, 0.4])
    with col1:
        st.header("Problem Context")
    with col2:
        import_env()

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
                col1, col2 = st.columns([0.7, 0.3])
                with col1:
                    col["name"] = st.text_input(
                        "Feature Name",
                        value=col["name"],
                        key=f"feature_name_{col['id']}"
                    )
                with col2:
                    st.write("")
                    st.write("")
                    if st.button(
                        "Remove Feature",
                        type='secondary',
                        width="stretch",
                        key=f"remove_feature_{col['id']}"
                    ):
                        st.session_state.central_node.state["columns"].remove(col)
                        st.rerun()
                col["type"] = st.selectbox(
                    "Feature Type",
                    ["Categorical", "Binary", "Continuous Real", "Continuous Integer"],
                    index = ["Categorical", "Binary",
                             "Continuous Real", "Continuous Integer"].index(col["type"]),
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
                                    "strictly following the format: "
                                    "category1-description1, category2-description2, ...",
                        key=f"feature_cats_{col['id']}"
                    )
        if st.button("Add Feature", type='secondary', width="stretch"):
            st.session_state.central_node.state["columns"].append(
                {
                    "name": f"Feature {max([col["id"] for col in st.session_state.central_node.state["columns"]]+[-1]) + 1}",
                    "type": "Categorical",
                    "description": "",
                    "categories": "",
                    "id": max(
                        [col["id"] for col in st.session_state.central_node.state["columns"]]+[-1]
                    ) + 1
                }
            )
            st.rerun()

    col1, col2 = st.columns([0.6, 0.4])

    st.header("LADCurate Environment Setup")

    setup_environment()

    if st.button("Finish Setup", type='primary', width="stretch"):
        st.session_state.setup_done = True
        log.info("[Setup] Simulated distributed learning environment setup completed.")
        st.rerun()
