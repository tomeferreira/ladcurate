import streamlit as st
import streamlit.components.v1 as components

def show_data_card():
    """
    Will get redone from 0
    """
    st.title("Data Card")
    ### UPDATES ###

    st.session_state.card.json_to_md(st.session_state.card_json)

    ### RENDERS ###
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

    st.download_button(
        label="⬇ Export HTML",
        data=rendered,
        file_name=f"data_card_{st.session_state.card_json["summary"]["dataset_name"]}.html",
        mime="text/html"
    )

    components.html(rendered, height=800, scrolling=True)
