"""
Module for identifying extra patterns using an LLM.
"""
import streamlit as st

from src.curatedata.app.components.patterns import get_patterns_html
from src.curatedata.app.core.helpers import get_patterns

@st.dialog(title="Generate extra patterns with LLM", width="large")
def generate_extra_patterns():
    """
    Generates extra patterns using a large language model (LLM) and displays them in a dialog.
    The user can choose to ignore individual patterns, add all remaining 
    patterns to the environment, or discard all remaining patterns.
    """
    if "new_patterns" not in st.session_state:
        with st.spinner("Generating extra patterns with LLM..."):
            st.session_state.new_patterns = get_patterns(
                dataset_name=st.session_state.central_node.state["dataset_name"],
                context={
                    "Context": st.session_state.central_node.state["context"],
                    "Features": st.session_state.central_node.state["context_features"]
                }
            )
    for pattern in st.session_state.new_patterns["patterns"]:
        with st.container(border=True):
            st.markdown(f"### {pattern['description']}")
            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                pattern_html = get_patterns_html(pattern, after_search=False)
                st.markdown(pattern_html, unsafe_allow_html=True)
            with col2:
                if st.button(
                    "Ignore pattern",
                    type="secondary",
                    width="stretch",
                    key=f"ignore_new_{pattern['description']}"
                ):
                    st.session_state.new_patterns["patterns"] = [
                        p for p in st.session_state.new_patterns["patterns"]
                        if p["description"] != pattern["description"]
                    ]
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Add remaining patterns to environment", type="primary", width="stretch"):
            if "llm_patterns" not in st.session_state.central_node.state:
                st.session_state.central_node.state["llm_patterns"] = {"patterns": []}
            last_p_id = max(
                [
                    p.get("id", -1) for p in \
                    st.session_state.central_node.state["llm_patterns"]["patterns"]
                ],
                default=-1
            )
            for i, pattern in enumerate(st.session_state.new_patterns["patterns"]):
                pattern["id"] = last_p_id + i + 1
            st.session_state.central_node.state["llm_patterns"]["patterns"].extend(
                st.session_state.new_patterns["patterns"]
            )
            st.session_state.pending_toast.append(
                {
                    "text": f"Added {len(st.session_state.new_patterns['patterns'])} "
                            "new patterns to the environment!",
                    "icon": "✅"
                }
            )
            st.session_state.pop("new_patterns")
            st.rerun()
    with col2:
        if st.button("Discard remaining patterns", type="secondary", width="stretch"):
            st.session_state.pop("new_patterns")
            st.session_state.pending_toast.append(
                {
                    "text": "Discarded new patterns.",
                    "icon": "ℹ️"
                }
            )
            st.rerun()
    return
