"""
Module for caption and notes components in the Streamlit app.
These are used in the Data Card Editor.
"""
import streamlit as st
from typeguard import typechecked

@typechecked
def show_caption(card_json_subgroup: dict, label: str, key: str):
    """
    Display a text area for the caption of a data card.

    Args:
        card_json_subgroup (dict): The dictionary containing the data card information.
        label (str): The label for the text area.
        key (str): The unique key for the Streamlit widget.
    """
    card_json_subgroup["caption"] = st.text_area(
        label,
        placeholder="Provide a caption for the above table or visualization",
        value=card_json_subgroup["caption"],
        key=key
    )

@typechecked
def show_notes(card_json_subgroup: dict, label: str, key: str):
    """
    Display a text area for additional notes of a data card.

    Args:
        card_json_subgroup (dict): The dictionary containing the data card information.
        label (str): The label for the text area.
        key (str): The unique key for the Streamlit widget.
    """
    card_json_subgroup["notes"] = st.text_area(
        label,
        placeholder="Additional Notes",
        value=card_json_subgroup["notes"],
        key=key
    )
