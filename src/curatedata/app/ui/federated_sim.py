import streamlit as st

from src.curatedata.app.components.setup_simulated_federated import setup_simulated_federated
from src.curatedata.app.core.federated_sim import get_patterns
from src.curatedata.utils.helpers import sort_patterns_by_occurrence
from src.curatedata.app.components.patterns import get_patterns_html

def show_federated_sim():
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
        tab_gen, tab_pattern, tab_struct = st.tabs(["General", "Patterns", "Structure"])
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
                    "Nodes": [node["name"] for node in region_node.get("local_nodes", [])]
                }

                st.dataframe(
                    data_region,
                    width="stretch",
                    hide_index=True
                )

        with tab_pattern:
            st.header("Data patterns")
            if "llm_patterns" not in st.session_state:
                st.session_state.context_features = {
                                                    "Age": {
                                                        "type": "Continuous Integer",
                                                        "description": "years"
                                                    },
                                                    "BMI": {
                                                        "type": "Continuous Real",
                                                        "description": "kg/m2"
                                                    },
                                                    "Glucose": {
                                                        "type": "Continuous Integer",
                                                        "description": "mg/dL"
                                                    },
                                                    "Insulin": {
                                                        "type": "Continuous Real",
                                                        "description": "µU/mL"
                                                    },
                                                    "HOMA": {
                                                        "type":"Continuous Real",
                                                        "description":""
                                                    },
                                                    "Leptin": {
                                                        "type":"Continuous Real",
                                                        "description":"(ng/mL)"
                                                    },
                                                    "Adiponectin": {
                                                        "type":"Continuous Real",
                                                        "description":"µg/mL"
                                                    },
                                                    "Resistin": {
                                                        "type":"Continuous Real",
                                                        "description":"ng/mL"
                                                    },
                                                    "MCP.1": {
                                                        "type":"Continuous Real",
                                                        "description":"pg/dL"
                                                    },
                                                    "Classification": {
                                                        "type":"Binary",
                                                        "description":"Target class, measures condition of patient",
                                                        "categories": "1=Healthy controls, 2=Patients"
                                                    }
                                                }
                with st.spinner("Getting expected patterns..."):
                    st.session_state.llm_patterns = get_patterns(
                        dataset_name=st.session_state.simulation_setup["dataset_name"],
                        context={
                            "Context": st.session_state.simulation_setup["context"],
                            "Features": st.session_state.context_features
                        }
                    )
            sorted_items = sort_patterns_by_occurrence(
                st.session_state.llm_patterns["patterns"]
            )
            for pattern in sorted_items:
                st.markdown(f"#### {pattern['description']}")
                st.markdown(
                    get_patterns_html(pattern, after_search=False),
                    unsafe_allow_html=True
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
