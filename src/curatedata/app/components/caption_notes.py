import streamlit as st


def show_caption(card_json_subgroup: dict, label: str, key: str):
    if "caption" not in card_json_subgroup:
        card_json_subgroup["caption"] = ""

    card_json_subgroup["caption"] = st.text_area(
        label,
        placeholder="Provide a caption for the above table or visualization",
        value=card_json_subgroup["caption"],
        key=key
    )

def show_notes(card_json_subgroup: dict, label: str, key: str):
    if "notes" not in card_json_subgroup:
        card_json_subgroup["notes"] = ""

    card_json_subgroup["notes"] = st.text_area(
        label,
        placeholder="Additional Notes",
        value=card_json_subgroup["notes"],
        key=key
    )
