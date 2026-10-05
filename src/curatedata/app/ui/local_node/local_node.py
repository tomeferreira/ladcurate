"""
Module for the local node interface in the Streamlit application.
"""
import streamlit as st
import json
from jsonschema import validate, ValidationError
from typeguard import typechecked

from src.curatedata.app.helpers import load_config
from src.curatedata.app.helpers import handle_card_json_upload, reset_dataset
from src.curatedata.app.ui.local_node.profilling import show_profiling
from src.curatedata.app.ui.local_node.visualisation import show_visualisation
from src.curatedata.app.ui.local_node.data_issues import show_data_issues
from src.curatedata.app.ui.local_node.data_card_editor import show_data_card_editor
from src.curatedata.app.ui.local_node.data_card import show_data_card
from src.curatedata.app.ui.shared.notifications import show_notifications
from src.curatedata.app.helpers import upload_dataset
from src.curatedata.app.components.upload_extra_data import upload_extra_data

config = load_config()

@typechecked
def show_local_node_interface(node, reg_node_id: int, log):
    """
    Main function to display the interface for a local node in the Streamlit application.

    Args:
        node: The local node object.
        reg_node_id (int): The ID of the regional node associated with this local node.
        log: Logger object for logging information and errors.
    """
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
        upload_dataset(node.state, f"reg_{reg_node_id}_local_{node.get_id()}")
        if "dataset" in node.state and node.state["dataset"] is not None:
            st.rerun()

    with st.sidebar:

        if st.button("Back to Central Node", type="primary", width="stretch"):
            st.session_state.pop("selected_node", None)
            st.session_state.pop("last_uploaded_card", None)
            st.rerun()

        if "dataset" in node.state and node.state["dataset"] is not None:

            if st.button("Upload Additional Data", type="secondary", width="stretch"):
                upload_extra_data(reg_node_id, node, log)

        else:
            st.session_state.page = None

        if "logger" in node.state and node.state["logger"].dataset_version > 1:
            st.button(
                "Rolback Dataset",
                on_click=lambda n=node: reset_dataset(state=n.state),
                width="stretch",
                type="secondary"
            )
            pass

        if "dataset" in node.state and node.state["dataset"] is not None:

            csv = node.state["dataset"].to_csv(index=False)

            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"{node.state["card_json"]["summary"]["dataset_name"]}.csv",
                mime="text/csv",
                width="stretch"
            )

            card = st.file_uploader(
                "Upload Card",
                type=["json"],
                key="card_uploader",
                help="Upload a JSON file to update the data card with its contents.\n" +
                    "The JSON should follow the same structure as the one " + 
                    "exported from the data card page. " +
                    "Fields such as data statistics will be updated " + 
                    "to reflect the current dataset."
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

            if "dataset" in node.state and node.state["dataset"] is not None:
                st.markdown("### Navigate")
                st.session_state.page = st.radio(
                    "Navigation",
                    ["Notifications", "Data Profiling", "Visualisation",
                        "Data Issues", "Data Card Editor", "Data Card"],
                    label_visibility="collapsed"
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
    elif st.session_state.page == "Notifications":
        log.info("[General] Showing notifications page.")
        show_notifications(node)
