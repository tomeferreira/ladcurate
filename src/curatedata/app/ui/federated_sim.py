import streamlit as st
import logging
import io
import json
import pickle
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
from components.patterns import format_feature

config = load_config()
log = logging.getLogger("streamlit_app")

def _prettify_report(report):
    """
    Similar function to the ```get_patterns_html``` function, but for the report.
    """
    html = ""

    for pattern, info in report.items():
        html += f"<h3 style='margin-top: 20px;'>{pattern}</h3>"

        if info["occurrence"] == "COMMON":
            color = "#2ca24c"
        elif info["occurrence"] == "UNCOMMON":
            color = "#e6a23c"
        elif info["occurrence"] == "RARE":
            color = "#e83838"
        else:
            raise ValueError(f"Unknown occurrence type: {info['occurrence']}")

        features_items = "".join(
            f"<li>{format_feature(name, val)}</li>"
            for name, val in info["features"].items()
        )

        html += (
            "<div style='display: flex; align-items: center; gap: 20px;'>"

            # Badge
            f"<div style='"
            f"min-width: 120px; height: 120px; "
            f"border: 4px solid {color}; border-radius: 50%;"
            f"display: flex; align-items: center; justify-content: center;"
            f"color: {color}; font-weight: bold; font-size: 20px;'>"
            f"{info['occurrence']}"
            f"</div>"

            # Features
            "<div style='display: flex; flex-direction: column; gap: 4px;'>"
            "<p style='margin: 0;'>Features:</p>"
            f"<ul style='margin: 0;'>{features_items}</ul>"
            "</div>"

            "</div>"
        )

        rows = ""
        for regional_node, local_nodes in info["nodes"].items():
            local_nodes_list = list(local_nodes.items())
            for i, (local_node, local_report) in enumerate(local_nodes_list):
                if i == 0:
                    rows += (
                        f"<tr>"
                        f"<td rowspan='{len(local_nodes_list)}' style='padding: 4px 12px; text-align: center; vertical-align: middle; font-weight: bold; border-right: 1px solid #ccc;'>{regional_node}</td>"
                        f"<td style='padding: 4px 12px;'>{local_node}</td>"
                        f"<td style='padding: 4px 12px;'>{local_report['count']}</td>"
                        f"<td style='padding: 4px 12px;'>{round(local_report['percentage'], 2)}%</td>"
                        f"</tr>"
                    )
                else:
                    rows += (
                        f"<tr>"
                        f"<td style='padding: 4px 12px;'>{local_node}</td>"
                        f"<td style='padding: 4px 12px;'>{local_report['count']}</td>"
                        f"<td style='padding: 4px 12px;'>{round(local_report['percentage'], 2)}%</td>"
                        f"</tr>"
                    )

        html += (
            "<div style='margin-top: 8px;'>"
            "<table style='margin-top: 4px; border-collapse: collapse;'>"
            "<thead>"
            "<tr>"
            "<th style='padding: 4px 12px; text-align: left; border-right: 1px solid #ccc;'>Region</th>"
            "<th style='padding: 4px 12px; text-align: left;'>Node</th>"
            "<th style='padding: 4px 12px; text-align: left;'>Count</th>"
            "<th style='padding: 4px 12px; text-align: left;'>Percentage</th>"
            "</tr>"
            "</thead>"
            f"<tbody>{rows}</tbody>"
            "</table>"
            "</div>"
        )

    return html


def show_federated_sim():
    if "selected_node" in st.session_state:
        reg_name = st.session_state.selected_node.split(" - ")[0]
        local_name = st.session_state.selected_node.split(" - ")[1]
        reg_node = next(
            (reg_node for reg_node in st.session_state.central_node.get_regional_nodes()
             if reg_node.name == reg_name),
            None
        )
        node = next(
            (local_node for local_node in reg_node.get_local_nodes()
             if local_node.name == local_name),
            None
        )

        if "card_json" not in node.state:
            with open(config["paths"]["templates"]["card_json"], "r", encoding="utf-8") as f:
                node.state["card_json"] = json.load(f)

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

        if "dataset" not in node.state or node.state["dataset"] is None:
            upload_dataset(node.state, f"reg_{reg_node.id}_local_{node.id}")

        with st.sidebar:
            st.markdown("## Curate Data")
            st.markdown("Dataset Curation Framework")
            st.divider()

            if "dataset" in node.state and node.state["dataset"] is not None:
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

            if "changed" in node.state and node.state["changed"]:
                st.button(
                    "Reset Dataset",
                    on_click=lambda n=node: reset_dataset(state=n.state),
                    type="secondary"
                )
                pass

            if "dataset" in node.state and node.state["dataset"] is not None:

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

                            node.state["card_json"] = card_json
                            st.session_state.last_uploaded_card = card.file_id
                            handle_card_json_upload(node.state)

                        except ValidationError as e:
                            st.error(f"Invalid card format: {e.message}")

                csv = node.state["dataset"].to_csv(index=False)

                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"{node.state["card_json"]["summary"]["dataset_name"]}.csv",
                    mime="text/csv"
                )

        if "page" not in st.session_state:
            st.session_state.page = "Data Profiling"

        if st.session_state.page == "Data Profiling":
            log.info("[General] Showing data profiling page.")
            show_profiling(node.state, node)
        elif st.session_state.page == "Visualisation":
            log.info("[General] Showing visualisation page.")
            show_visualisation(node.state)
        elif st.session_state.page == "Data Issues":
            log.info("[General] Showing data issues page.")
            show_data_issues(node.state)
        elif st.session_state.page == "Data Card Editor":
            log.info("[General] Showing data card editor page.")
            show_data_card_editor(node.state)
        elif st.session_state.page == "Data Card":
            log.info("[General] Showing data card page.")
            show_data_card(node.state)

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
                            len(st.session_state.central_node.regional_nodes),
                            sum(
                                len(reg_node.get_local_nodes())
                                for reg_node in st.session_state.central_node.get_regional_nodes()
                            ),
                            sum(
                                1
                                for reg_node in st.session_state.central_node.get_regional_nodes()
                                for local_node in reg_node.get_local_nodes()
                                if not local_node.state.get("is_setup", False)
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
                            reg_node.name
                            for reg_node in st.session_state.central_node.get_regional_nodes()
                        ]
                    )

                    region_node = next(
                        (reg_node for reg_node in st.session_state.central_node.get_regional_nodes()
                          if reg_node.name == region),
                        None
                    )

                    data_region = {
                        "Nodes": [node.name for node in region_node.get_local_nodes()],
                        "Status": [
                            "✅ Set up" if node.state.get("is_setup", False) else "❌ Not set up"
                            for node in region_node.get_local_nodes()
                        ]
                    }

                    st.dataframe(
                        data_region,
                        width="stretch",
                        hide_index=True
                    )

            with tab_struct:
                col1, col2, col3 = st.columns([0.6, 0.3, 0.1])
                with col1:
                    st.header("Environment structure")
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
                with col3:
                    st.write("")
                    st.write("")
                    buffer = io.BytesIO()
                    pickle.dump(st.session_state.central_node, buffer)
                    buffer.seek(0)
                    st.download_button(
                        label="Export environment",
                        data=buffer,
                        file_name="environment.pkl",
                        mime="application/octet-stream",
                        type="primary",
                        width='stretch'
                    )
                col1, col2 = st.columns([0.9,0.1])
                with col1:
                    selected_node = st.selectbox(
                        "Select a node to go to its interface",
                        options=[
                            f"{reg_node.name} - {local_node.name}"
                            for reg_node in st.session_state.central_node.get_regional_nodes()
                            for local_node in reg_node.get_local_nodes()
                        ]
                    )
                with col2:
                    st.write("")
                    st.write("")
                    if st.button("Go to interface", type="primary"):
                        st.session_state.selected_node = selected_node
                        st.rerun()

                setup_environment()

            with tab_pattern:
                st.header("Data patterns")
                if "llm_patterns" not in st.session_state.central_node.state:
                    with st.spinner("Getting expected patterns..."):
                        if "context_features" not in st.session_state.central_node.state:
                            context_features = [
                                (
                                    f"{col["name"]} -> {col['type']} ({col['description']} {{{col['categories']}}})"
                                    if col["type"] in ["Categorical", "Binary"]
                                    else
                                    f"{col["name"]} -> {col['type']} ({col['description']})"
                                )
                                for col in st.session_state.central_node.state["columns"]
                            ]
                            st.session_state.central_node.state["context_features"] = "; ".join(context_features)
                        st.session_state.central_node.state["llm_patterns"] = get_patterns(
                            dataset_name=st.session_state.central_node.state["dataset_name"],
                            context={
                                "Context": st.session_state.central_node.state["context"],
                                "Features": st.session_state.central_node.state["context_features"]
                            }
                        )
                        for reg_node in st.session_state.central_node.get_regional_nodes():
                            reg_node.state["context_features"] = st.session_state.central_node.state["context_features"]
                            reg_node.state["llm_patterns"] = st.session_state.central_node.state["llm_patterns"]
                            for local_node in reg_node.get_local_nodes():
                                local_node.state["context_features"] = st.session_state.central_node.state["context_features"]
                                local_node.state["llm_patterns"] = st.session_state.central_node.state["llm_patterns"]
                sorted_items = sort_patterns_by_occurrence(
                    st.session_state.central_node.state["llm_patterns"]["patterns"]
                )
                for pattern in sorted_items:
                    st.markdown(f"#### {pattern['description']}")
                    st.markdown(
                        get_patterns_html(pattern, after_search=False),
                        unsafe_allow_html=True
                    )

            with tab_report:
                st.header("Report")

                with st.spinner("Generating report..."):
                    report = st.session_state.central_node.get_patterns_report()
                    pretty_report = _prettify_report(report)
                    st.markdown(pretty_report, unsafe_allow_html=True)
