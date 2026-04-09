import streamlit as st
import logging

log = logging.getLogger("streamlit_app")

@st.dialog("Comment and Save", width="small")
def comment_and_save_modal():
    comment = st.text_area(
        "Add a comment about this image:",
        placeholder="E.g. This images shows that missingness follows a clear trend..."
    )
    if st.button("✅ Save", width="stretch"):
        ########
        # TODO #
        ########
        log.info("[Visualisation] Image saved with comment: %s", comment)
        st.success("Image and comment saved successfully!")
    if st.button("✖ Cancel", width="stretch"):
        pass
