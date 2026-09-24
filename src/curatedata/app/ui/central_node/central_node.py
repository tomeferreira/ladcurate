"""
Central Node interface for the Streamlit application.
"""
import streamlit as st

from src.curatedata.app.helpers import reset_state
from src.curatedata.app.ui.central_node.insights_and_monotiring import show_insights_and_monitoring
from src.curatedata.app.ui.central_node.patterns import show_pattern_interface
from src.curatedata.app.ui.central_node.report_agent import show_report_agent
from src.curatedata.app.core.helpers import import_env, export_env
from src.curatedata.app.ui.shared.notifications import show_notifications
from src.curatedata.app.components.setup_simulated_federated import setup_environment
from src.curatedata.utils.helpers import load_config

config = load_config()

def _show_characteristics_interface(node):
    """
    Displays the interface for modifying the characteristics of the environment in the central node.
    This includes the following components:
    - Problem Name: A text input for the name of the problem or dataset.
    - Description / Context: A text area for providing a description or context of the simulation.
    - Features: A section for adding, modifying, and removing features of the data, including their
    name, type, description, and categories (if applicable).

    Args:
        node: The central node object.
    """

    st.header("Environment characteristics")

    dataset_name_temp = st.text_input(
        "Problem / Dataset Name",
        value=node.state.get("dataset_name", ""),
        placeholder="What is the problem or dataset that "
                    "this simulation will be based on?",
        key="dataset_name_input"
    )

    context_temp = st.text_area(
        "Description / Context",
        value=node.state.get("context", ""),
        placeholder="Describe the context of this simulation..."
    )

    with st.expander("Features", expanded=True):
        st.markdown(
            "Add the features that the datasets will contain. "
            "Additionally, provide a type, description and categories (when relevant)."
        )
        columns = node.state.get("columns", []).copy()
        for col in columns:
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
                        node.state["columns"].remove(col)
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
                        placeholder="List the categories for this feature strictly "
                                    "following the format: "
                                    "category1-description1, category2-...",
                        key=f"feature_cats_{col['id']}"
                    )
        if st.button("Add Feature", type='secondary', width="stretch"):
            node.state["columns"].append(
                {
                    "name": f"Feature {max([col["id"] for col in node.state["columns"]]+[-1]) + 1}",
                    "type": "Categorical",
                    "description": "",
                    "categories": "",
                    "id": max([col["id"] for col in node.state["columns"]]+[-1]) + 1
                }
            )
            st.rerun()

    if st.button("Save Changes", type="primary", width="stretch"):
        node.state["dataset_name"] = dataset_name_temp
        node.state["context"] = context_temp
        node.state["columns"] = columns
        #### Temp,
        #### deveria enviar uma notificação para os locais,
        #### e estes poderiam, ou não, aceitar
        node.update_shared()
        ####
        st.session_state.pending_toast.append(
            {
                "text": "Environment characteristics updated.",
                "icon": "✅"
            }
        )
        st.rerun()

def show_central_node_interface(node, log) -> None:
    """
    Displays the interface for the central node in the simulated federated learning environment.
    This contains the following components:
    - Insights and Monitoring: Contains information regarding the occurence of patterns 
      over time and across local nodes.
    - Environment Characteristics: Allows the user to change information regarding the problem,
      such as the dataset name, context and features.
    - Environment Structure: Allows the user to import/export the environment structure and set
      up / change the environment structure.
    - Notifications: Displays notifications received from local nodes.
    - Patterns: Displays the patterns that have been identified using LLMs, manually, or through
      clustering (in the various local nodes).
    - Report Agent: Displays the report generated by the report agent, which uses information such
      as environment structure, local node statistics and pattern occurence to generate a report
      of the current state of the federated environment.
    Args:
        node: The central node object.
        log: The logger object for logging information.
    """

    st.markdown(
        "<h1 style='text-align:center;'>Interface for Central Node</h1>",
        unsafe_allow_html=True
    )

    st.divider()

    with st.sidebar:
        if st.button("Reset Environment", type="primary", width="stretch"):
            reset_state()

    tab_gen, tab_notifications, tab_characteristics, tab_pattern, tab_struct, tab_report = st.tabs(
        ["General", "Notifications", "Characteristics", "Patterns", "Structure", "Report"]
    )
    with tab_gen:
        show_insights_and_monitoring(node)

    with tab_characteristics:
        _show_characteristics_interface(node)

    with tab_struct:
        col1, col2, col3 = st.columns([0.6, 0.3, 0.1])
        with col1:
            st.header("Environment structure")
        with col2:
            import_env()
        with col3:
            st.write("")
            st.write("")
            export_env()

        col1, col2 = st.columns([0.9,0.1])
        with col1:
            selected_node = st.selectbox(
                "Select a node to go to its interface",
                options=[
                    f"{reg_node.get_name()} - {local_node.get_name()}"
                    for reg_node in node.get_regional_nodes()
                    for local_node in reg_node.get_local_nodes()
                ]
            )
        with col2:
            st.write("")
            st.write("")
            if st.button(
                "Go to interface",
                type="primary",
                width="stretch"
            ):
                st.session_state.selected_node = selected_node
                st.rerun()

        setup_environment()

    with tab_notifications:
        show_notifications(node, is_central=True)

    with tab_pattern:
        show_pattern_interface(node)

    with tab_report:
        show_report_agent(node)
