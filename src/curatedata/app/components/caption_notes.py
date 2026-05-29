import streamlit as st
from typeguard import typechecked

@typechecked
def show_caption(card_json_subgroup: dict, label: str, key: str):
    card_json_subgroup["caption"] = st.text_area(
        label,
        placeholder="Provide a caption for the above table or visualization",
        value=card_json_subgroup["caption"],
        key=key
    )

@typechecked
def show_notes(card_json_subgroup: dict, label: str, key: str):
    card_json_subgroup["notes"] = st.text_area(
        label,
        placeholder="Additional Notes",
        value=card_json_subgroup["notes"],
        key=key
    )
