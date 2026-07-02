import streamlit as st
import logging

from ui.federated_sim import show_federated_sim

from src.curatedata.utils.helpers import load_config

log = logging.getLogger("streamlit_app")
config = load_config()

st.set_page_config(
    page_title="Curate Data",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "pending_toast" not in st.session_state:
    st.session_state.pending_toast = []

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

show_federated_sim()
