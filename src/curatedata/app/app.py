"""
Main entry point for the Streamlit application.
Sets up the page configuration and displays the federated simulation interface.
"""
import streamlit as st

from ui.federated_sim import show_federated_sim

st.set_page_config(
    page_title="LADCurate",
    layout="wide",
    initial_sidebar_state="collapsed"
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
