import streamlit as st
import logging

from ui.profilling import show_profiling
from ui.visualisation import show_visualisation
from ui.data_issues import show_data_issues
from ui.data_card_editor import show_data_card_editor
from ui.data_card import show_data_card

from _development_only import show_session_state

from components.upload_modal import upload_modal
from helpers import handle_dataset_rollback
from src.curatedata.loggers.loggers import RunLogger

log = logging.getLogger("streamlit_app")

if "logger" not in st.session_state:
    st.session_state.logger = RunLogger()

st.set_page_config(
    page_title="Curate Data",
    layout="wide",
    initial_sidebar_state="expanded"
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

def _reset_dataset():
    state = st.session_state
    state.df = state.df.copy()
    state.changed = False
    state.logger.log_transformation(
            operation = "Dataset Reset",
            reason = "User Triggered"
        )
    # Por agora fica sempre para o 1º, depois posso alterar
    handle_dataset_rollback(1)

with st.sidebar:
    st.markdown("## Curate Data")
    st.markdown("Dataset Curation Framework")
    st.markdown("---")

    if st.button("📂 Load Dataset", width="stretch"):
        upload_modal()

    if st.button("Show current session state"):
        show_session_state()

    if "df" in st.session_state:
        st.markdown("---")
        st.markdown("### Navigate")
        st.session_state.page = st.radio(
            "Navigation",
            ["Data Profiling", "Visualisation", "Data Issues", "Data Card Editor", "Data Card"],
            label_visibility="collapsed"
        )
    else:
        st.session_state.page = None

    st.markdown("---")

    if "changed" in st.session_state and st.session_state.changed:
        st.button("Reset Dataset", on_click=_reset_dataset)
    
    if "df" in st.session_state:
        csv = st.session_state.df.to_csv(index=False)

        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=f"{st.session_state.card_json["summary"]["dataset_name"]}.csv",
            mime="text/csv"
        )

if "df" not in st.session_state:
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
