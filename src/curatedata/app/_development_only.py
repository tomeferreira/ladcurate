import streamlit as st


@st.dialog("Session State", width="large")
def show_session_state():
	st.json(st.session_state)
