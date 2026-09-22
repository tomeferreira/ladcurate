"""
Module containing the function to display the data card in the Streamlit app.
"""
import streamlit as st
import streamlit.components.v1 as components
import logging
import json

log = logging.getLogger("streamlit_app")

def show_data_card(state):
    """
    Displays the data card in the Streamlit app.
    This function updates the data card with the current JSON, renders it, 
    and provides options to export the card in HTML, Markdown, and JSON formats.
    It also includes a custom style for the iframe displaying the card.

    Args:
        state (dict): The current node state.
    """
    st.title("Data Card")
    ### UPDATES ###
    log.info("[Data Card] Updating data card with current JSON")
    state["card"].json_to_md(state["card_json"])
    log.info("[Data Card] Data card updated successfully")

    ### RENDERS ###
    log.info("[Data Card] Rendering data card")
    state["card"].render()
    rendered = state["card"].compile_card()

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
        file_name=f"data_card_{state["card_json"]['summary']['dataset_name']}.html",
        mime="text/html",
        on_click=lambda: log.info("[Data Card] HTML export initiated")
    )

    c2.download_button(
        label="⬇ Export Markdown",
        data=state["card"].get_markdown(),
        file_name=f"data_card_{state["card_json"]['summary']['dataset_name']}.md",
        mime="text/markdown",
        on_click=lambda: log.info("[Data Card] Markdown export initiated")
    )

    c3.download_button(
        label="⬇ Export JSON",
        data=json.dumps(state["card_json"], indent=2),
        file_name=f"data_card_{state["card_json"]['summary']['dataset_name']}.json",
        mime="application/json",
        on_click=lambda: log.info("[Data Card] JSON export initiated")
    )

    components.html(rendered, height=800, scrolling=True)

    log.info("[Data Card] Data card rendered successfully")
