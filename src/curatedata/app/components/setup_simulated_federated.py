"""
Streamlit function to setup the simulated federated learning environment.
"""
import streamlit as st

def setup_simulated_federated():

    if "simulation_setup" not in st.session_state:
        st.session_state.simulation_setup = {
            "regional_nodes": []
        }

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
        st.session_state.simulation_setup["columns"] = []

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

                st.markdown(
                    "Add local nodes to this regional node."
                )

                local_id = 0

                for local_node in reg_node.get(
                    "local_nodes",
                    []
                ):
                    with st.expander(f"{local_node["name"]}", expanded=False):
                        local_node["name"] = st.text_input(
                            "Local Node Name",
                            value=local_node["name"],
                            key=f"local_name_{reg_node['id']}_{local_node['id']}"
                        )

                        st.markdown(
                            "This is a local node. You can add a dataset to this node."
                        )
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
        st.rerun()
