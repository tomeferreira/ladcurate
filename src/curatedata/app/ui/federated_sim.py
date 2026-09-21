"""
Functions related to the visualisation of the simulated federated learning
component of the application.
"""
import streamlit as st
import logging

from src.curatedata.app.ui.local_node.local_node import show_local_node_interface
from src.curatedata.app.ui.central_node.central_node import show_central_node_interface
from src.curatedata.app.components.setup_simulated_federated import setup_simulated_federated
from src.curatedata.utils.helpers import load_config

config = load_config()
log = logging.getLogger("streamlit_app")

def show_federated_sim():
    """
    Shows the interface for the simulated federated learning component of the application.
    This includes the following situations:
    - If the setup is not done, it shows the setup interface.
    - If a local node is selected, it shows the interface for that local node.
    - If no local node is selected, it shows the interface for the central node.
    """
    if "pending_toast" in st.session_state:
        if len(st.session_state.pending_toast) > 0:
            toast_info = st.session_state.pop("pending_toast")
            for toast in toast_info:
                st.toast(toast["text"], icon=toast.get("icon", "ℹ️"), duration="long")
            st.session_state.pending_toast = []

    if "setup_done" not in st.session_state or not st.session_state.setup_done:
        st.markdown(
            "<h1 style='text-align:center;'>LADCurate</h1>",
            unsafe_allow_html=True
        )

        st.divider()

        setup_simulated_federated()
    else:
        # Local Nodes
        if "selected_node" in st.session_state:
            reg_name = st.session_state.selected_node.split(" - ")[0]
            local_name = st.session_state.selected_node.split(" - ")[1]
            reg_node = next(
                (reg_node for reg_node in st.session_state.central_node.get_regional_nodes()
                if reg_node.get_name() == reg_name),
                None
            )
            if reg_node is None:
                st.error(f"Regional node '{reg_name}' not found.")
                return

            node = next(
                (local_node for local_node in reg_node.get_local_nodes()
                if local_node.get_name() == local_name),
                None
            )
            if node is None:
                st.error(f"Local node '{local_name}' not found in regional node '{reg_name}'.")
                return

            log.info(
                "[UI] Displaying interface for selected node: %s.", st.session_state.selected_node
            )
            show_local_node_interface(node, reg_node.get_id(), log)

        # Central Node
        else:
            log.info("[UI] Displaying Simulated Distributed Learning interface.")

            show_central_node_interface(st.session_state.central_node, log)
