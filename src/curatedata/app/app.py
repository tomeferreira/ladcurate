import streamlit as st
import logging
from jsonschema import validate, ValidationError
import json

from ui.profilling import show_profiling
from ui.visualisation import show_visualisation
from ui.data_issues import show_data_issues
from ui.data_card_editor import show_data_card_editor
from ui.data_card import show_data_card

from _development_only import show_session_state

from components.upload_modal import upload_modal
from ui.federated_sim import show_federated_sim
from helpers import handle_dataset_rollback, handle_card_json_upload
from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.utils.helpers import load_config

log = logging.getLogger("streamlit_app")
config = load_config()

st.set_page_config(
    page_title="Curate Data",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "mode" not in st.session_state:
    st.write("")
    st.markdown(
            "<h1 style='text-align:center;'>Select an operation mode to begin:</h1>",
            unsafe_allow_html=True
        )
    col1, col2 = st.columns(2)
    with col1:
        st.write("")
        if st.button("Single Node Mode", width="stretch", type="primary"):
            st.session_state.mode = "single"
            st.rerun()
    with col2:
        st.write("")
        if st.button("Multi Node Mode", width="stretch", type="primary"):
            st.session_state.mode = "multi"
            st.rerun()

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

def _reset_dataset():
    state = st.session_state
    state.dataset = state.dataset.copy()
    state.changed = False
    state.logger.log_transformation(
            operation = "Dataset Reset",
            reason = "User Triggered"
        )
    # Por agora fica sempre para o 1º, depois posso alterar
    handle_dataset_rollback(1)

if st.session_state.get("mode","") == "single":
    if "logger" not in st.session_state:
        st.session_state.logger = RunLogger()

    with st.sidebar:
        st.markdown("## Curate Data")
        st.markdown("Dataset Curation Framework")
        st.divider()

        if st.button("📂 Load Dataset", width="stretch"):
            upload_modal()

        if st.button("Show current session state"):
            show_session_state()

        if "dataset" in st.session_state:
            st.divider()
            st.markdown("### Navigate")
            st.session_state.page = st.radio(
                "Navigation",
                ["Data Profiling", "Visualisation", "Data Issues", "Data Card Editor", "Data Card"],
                label_visibility="collapsed"
            )
        else:
            st.session_state.page = None

        st.divider()

        if "changed" in st.session_state and st.session_state.changed:
            st.button("Reset Dataset", on_click=_reset_dataset)

        if "dataset" in st.session_state:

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

                        st.session_state.card_json = card_json
                        st.session_state.last_uploaded_card = card.file_id
                        handle_card_json_upload()

                    except ValidationError as e:
                        st.error(f"Invalid card format: {e.message}")

            csv = st.session_state.dataset.to_csv(index=False)

            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"{st.session_state.card_json["summary"]["dataset_name"]}.csv",
                mime="text/csv"
            )

    if "dataset" not in st.session_state:
        st.markdown("")
        st.markdown(
            "<h1 style='text-align:center;'>Curate Data</h1>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<p style='text-align:center; color:#888; font-size:0.8rem; " +
            "letter-spacing:0.2em; text-transform:uppercase;'> " +
            "Upload a dataset to begin</p>",
            unsafe_allow_html=True
        )
    else:
        if "page" not in st.session_state:
            st.session_state.page = "Data Profiling"

        if st.session_state.page == "Data Profiling":
            log.info("[General] Showing data profiling page.")
            show_profiling()
        elif st.session_state.page == "Visualisation":
            log.info("[General] Showing visualisation page.")
            show_visualisation()
        elif st.session_state.page == "Data Issues":
            log.info("[General] Showing data issues page.")
            show_data_issues()
        elif st.session_state.page == "Data Card Editor":
            log.info("[General] Showing data card editor page.")
            show_data_card_editor()
        elif st.session_state.page == "Data Card":
            log.info("[General] Showing data card page.")
            show_data_card()

elif st.session_state.get("mode","") == "multi":
    show_federated_sim()
