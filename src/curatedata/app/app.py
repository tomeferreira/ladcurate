import streamlit as st


from ui.profilling import show_profiling
from ui.visualisation import show_visualisation
from ui.data_issues import show_data_issues
from ui.data_card_editor import show_data_card_editor
from ui.data_card import show_data_card

from _development_only import show_session_state

from components.upload_modal import upload_modal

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
        show_profiling()
    elif st.session_state.page == "Visualisation":
        show_visualisation()
    elif st.session_state.page == "Data Issues":
        show_data_issues()
    elif st.session_state.page == "Data Card Editor":
        show_data_card_editor()
    elif st.session_state.page == "Data Card":
        show_data_card()
