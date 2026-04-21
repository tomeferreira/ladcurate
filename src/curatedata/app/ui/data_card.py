import streamlit as st
import streamlit.components.v1 as components
import logging
import json

log = logging.getLogger("streamlit_app")

def show_data_card():
    """
    Will get redone from 0
    """
    st.title("Data Card")
    ### UPDATES ###
    log.info("[Data Card] Updating data card with current JSON")
    st.session_state.card.json_to_md(st.session_state.card_json)
    log.info("[Data Card] Data card updated successfully")

    ### RENDERS ###
    log.info("[Data Card] Rendering data card")
    st.session_state.card.render()
    rendered = st.session_state.card.compile_card()

    st.markdown("""
        <style>
            iframe {
                border-top: 2px solid #e0e0e0 !important;
                width: 100% !important;
            }
        </style>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    c1.download_button(
        label="⬇ Export HTML",
        data=rendered,
        file_name=f"data_card_{st.session_state.card_json['summary']['dataset_name']}.html",
        mime="text/html",
        on_click=lambda: log.info("[Data Card] HTML export initiated")
    )

    c2.download_button(
        label="⬇ Export Markdown",
        data=st.session_state.card.get_markdown(),
        file_name=f"data_card_{st.session_state.card_json['summary']['dataset_name']}.md",
        mime="text/markdown",
        on_click=lambda: log.info("[Data Card] Markdown export initiated")
    )

    c3.download_button(
        label="⬇ Export JSON",
        data=json.dumps(st.session_state.card_json, indent=2),
        file_name=f"data_card_{st.session_state.card_json['summary']['dataset_name']}.json",
        mime="application/json",
        on_click=lambda: log.info("[Data Card] JSON export initiated")
    )

    components.html(rendered, height=800, scrolling=True)

    log.info("[Data Card] Data card rendered successfully")
