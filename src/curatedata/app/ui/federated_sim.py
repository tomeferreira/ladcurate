import streamlit as st
import logging
import json
from jsonschema import validate, ValidationError

from src.curatedata.app.components.setup_simulated_federated import setup_simulated_federated, setup_environment
from src.curatedata.app.core.federated_sim import get_patterns
from src.curatedata.app.helpers import handle_card_json_upload, reset_dataset
from src.curatedata.utils.helpers import sort_patterns_by_occurrence, load_config
from src.curatedata.app.components.patterns import get_patterns_html

from ui.profilling import show_profiling
from ui.visualisation import show_visualisation
from ui.data_issues import show_data_issues
from ui.data_card_editor import show_data_card_editor
from ui.data_card import show_data_card
from helpers import upload_dataset

config = load_config()
log = logging.getLogger("streamlit_app")

def show_federated_sim():
    if "selected_node" in st.session_state:
        reg_name = st.session_state.selected_node.split(" - ")[0]
        local_name = st.session_state.selected_node.split(" - ")[1]
        reg_node = next(
            (reg_node for reg_node in st.session_state.simulation_setup.get(
                "regional_nodes",
                []
            ) if reg_node["name"] == reg_name),
            None
        )
        node = next(
            (local_node for local_node in reg_node.get(
                "local_nodes",
                []
            ) if local_node["name"] == local_name),
            None
        )

        if "card_json" not in node:
            with open(config["paths"]["templates"]["card_json"], "r", encoding="utf-8") as f:
                node["card_json"] = json.load(f)

        if "context_features" not in node:
            node["context_features"] = st.session_state.simulation_setup["context_features"]
        if "llm_patterns" not in node:
            node["llm_patterns"] = st.session_state.simulation_setup["llm_patterns"]

        log.info("[UI] Displaying interface for selected node: %s.", st.session_state.selected_node)
        st.markdown(
            f"<h1 style='text-align:center;'>Interface for {st.session_state.selected_node}</h1>",
            unsafe_allow_html=True
        )

        st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #111; }
    [data-testid="stSidebar"] * { color: #ccc !important; }
    .block-container { padding-top: 1.5rem; }
    h1, h2, h3 { font-family: Georgia, serif; }
    .section-header {
        font-size: 0.65rem;
        letter-spacing: 0.25em;
        text-transform: uppercase;
        color: #888;
        margin-bottom: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

        if "dataset" not in node or node["dataset"] is None:
            upload_dataset(reg_node, node, f"reg_{reg_node['id']}_local_{node['id']}")

        with st.sidebar:
            st.markdown("## Curate Data")
            st.markdown("Dataset Curation Framework")
            st.divider()

            if "dataset" in node and node["dataset"] is not None:
                st.markdown("### Navigate")
                st.session_state.page = st.radio(
                    "Navigation",
                    ["Data Profiling", "Visualisation", "Data Issues", "Data Card Editor", "Data Card"],
                    label_visibility="collapsed"
                )
            else:
                st.session_state.page = None

            if st.button("Back to overview", type="primary"):
                st.session_state.pop("selected_node", None)
                st.session_state.pop("last_uploaded_card", None)
                st.rerun()

            if "changed" in node and node["changed"]:
                st.button(
                    "Reset Dataset",
                    on_click=lambda n=node: reset_dataset(state=n),
                    type="secondary"
                )
                pass

            if "dataset" in node and node["dataset"] is not None:

                card = st.file_uploader(
                    "Upload Card",
                    type=["json"],
                    key="card_uploader",
                    help="Upload a JSON file to update the data card with its contents.\n" +
                        "The JSON should follow the same structure as the one " + 
                        "exported from the data card page. " +
                        "Fields such as data statistics will be updated to reflect the current dataset."
                )

                if card is not None and st.session_state.get("last_uploaded_card") != card.file_id:
                    with st.spinner("Loading card..."):
                        try:
                            with open(
                                config["paths"]["schemas"]["card"],
                                "r",
                                encoding="utf-8"
                            ) as f:
                                schema = json.load(f)
                            card_json = json.load(card)
                            validate(instance=card_json, schema=schema)

                            node["card_json"] = card_json
                            st.session_state.last_uploaded_card = card.file_id
                            handle_card_json_upload(node)

                        except ValidationError as e:
                            st.error(f"Invalid card format: {e.message}")

                csv = node["dataset"].to_csv(index=False)

                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"{node["card_json"]["summary"]["dataset_name"]}.csv",
                    mime="text/csv"
                )

        if "page" not in st.session_state:
            st.session_state.page = "Data Profiling"

        if st.session_state.page == "Data Profiling":
            log.info("[General] Showing data profiling page.")
            show_profiling(node)
        elif st.session_state.page == "Visualisation":
            log.info("[General] Showing visualisation page.")
            show_visualisation(node)
        elif st.session_state.page == "Data Issues":
            log.info("[General] Showing data issues page.")
            show_data_issues(node)
        elif st.session_state.page == "Data Card Editor":
            log.info("[General] Showing data card editor page.")
            show_data_card_editor(node)
        elif st.session_state.page == "Data Card":
            log.info("[General] Showing data card page.")
            show_data_card(node)

    else:
        log.info("[UI] Displaying Simulated Federated Learning interface.")

        st.markdown(
            "<h1 style='text-align:center;'>Simulated Federated Learning</h1>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<p style='text-align:center; color:#888; font-size:1rem; " +
            "letter-spacing:0em;'> " +
            "This mode simulates a federated learning environment with multiple nodes. " +
            "Each node has its own dataset and data card, but they represent to the "
            "same problem.</p>",
            unsafe_allow_html=True
        )

        st.divider()

        if "setup_done" not in st.session_state or not st.session_state.setup_done:
            setup_simulated_federated()

        else:
            tab_gen, tab_pattern, tab_struct, tab_report = st.tabs(
                ["General", "Patterns", "Structure", "Report"]
            )
            with tab_gen:
                col1, divider , col2 = st.columns([10.9,0.2,10.9])

                with col1:
                    st.header("General Overview")

                    general_data = {
                        "Metric": ["Nº of Regional Nodes", "Nº of Local Nodes", "Nº of Empty Local Nodes"],
                        "Value": [
                            len(st.session_state.simulation_setup["regional_nodes"]),
                            sum(
                                len(reg_node.get("local_nodes", []))
                                for reg_node in st.session_state.simulation_setup["regional_nodes"]
                            ),
                            sum(
                                1
                                for reg_node in st.session_state.simulation_setup["regional_nodes"]
                                for local_node in reg_node.get("local_nodes", [])
                                if not local_node.get("is_setup", False)
                            )
                        ]
                    }
                    st.dataframe(
                        general_data,
                        width="stretch",
                        hide_index=True,
                        column_config={
                                "Metric": st.column_config.Column(label=" "),
                                "Value": st.column_config.Column(label=" "),
                            }
                    )

                with divider:
                    st.html(
                        '''
                            <div class="divider-vertical-line"></div>
                            <style>
                                .divider-vertical-line {
                                    border-left: 2px solid rgba(49, 51, 63, 0.2);
                                    height: 400px;
                                    margin: auto;
                                }
                            </style>
                        '''
                    )

                with col2:
                    st.header("Regional Overview")

                    region = st.selectbox(
                        "Select a regional node",
                        options=[
                            reg_node["name"]
                            for reg_node in st.session_state.simulation_setup.get(
                                "regional_nodes",
                                []
                            )
                        ]
                    )

                    region_node = next(
                        (reg_node for reg_node in st.session_state.simulation_setup.get(
                            "regional_nodes",
                            []
                        ) if reg_node["name"] == region),
                        None
                    )

                    data_region = {
                        "Nodes": [node["name"] for node in region_node.get("local_nodes", [])],
                        "Status": [
                            "✅ Set up" if node.get("is_setup", False) else "❌ Not set up"
                            for node in region_node.get("local_nodes", [])
                        ]
                    }

                    st.dataframe(
                        data_region,
                        width="stretch",
                        hide_index=True
                    )

            with tab_struct:
                st.header("Environment structure")
                col1, col2 = st.columns([0.9,0.1])
                with col1:
                    selected_node = st.selectbox(
                        "Select a node to go to its interface",
                        options=[
                            f"{reg_node["name"]} - {local_node["name"]}"
                            for reg_node in st.session_state.simulation_setup.get(
                                "regional_nodes",
                                []
                            )
                            for local_node in reg_node.get(
                                "local_nodes",
                                []
                            )
                        ]
                    )
                with col2:
                    st.write("")
                    st.write("")
                    if st.button("Go to interface", type="primary"):
                        st.session_state.selected_node = selected_node
                        st.rerun()
                
                setup_environment()

            with tab_report:
                st.header("Report")
                st.markdown(
                    "This section will contain a report of the simulated federated "
                    "learning environment, "
                    "generated by the overall agent by merging information from all nodes."
                )
                st.markdown(
                    "NOT YET IMPLEMENTED"
                )

            with tab_pattern:
                st.header("Data patterns")
                if "llm_patterns" not in st.session_state.simulation_setup:
                    with st.spinner("Getting expected patterns..."):
                        if "context_features" not in st.session_state.simulation_setup:
                            context_features = [
                                (
                                    f"{col["name"]} -> {col['type']} ({col['description']} {{{col['categories']}}})"
                                    if col["type"] in ["Categorical", "Binary"]
                                    else
                                    f"{col["name"]} -> {col['type']} ({col['description']})"
                                )
                                for col in st.session_state.simulation_setup["columns"]
                            ]
                            st.session_state.simulation_setup["context_features"] = "; ".join(context_features)
                        st.session_state.simulation_setup["llm_patterns"] = get_patterns(
                            dataset_name=st.session_state.simulation_setup["dataset_name"],
                            context={
                                "Context": st.session_state.simulation_setup["context"],
                                "Features": st.session_state.simulation_setup["context_features"]
                            }
                        )
                sorted_items = sort_patterns_by_occurrence(
                    st.session_state.simulation_setup["llm_patterns"]["patterns"]
                )
                for pattern in sorted_items:
                    st.markdown(f"#### {pattern['description']}")
                    st.markdown(
                        get_patterns_html(pattern, after_search=False),
                        unsafe_allow_html=True
                    )
