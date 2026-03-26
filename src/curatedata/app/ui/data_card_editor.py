import streamlit as st

from core.data_card_editor import get_dataset_snapshot, get_description_statistics
from components.caption_notes import show_caption, show_notes

state = st.session_state

### HELPETS ###



### TABS CONTENT ###

def show_summary_tab():
    if "summary" not in state.card_json:
        state.card_json["summary"] = {}

    st.markdown("### Summary")

    st.markdown("#### Dataset Name")
    state.card_json["summary"]["dataset_name"] = st.text_input(
        "Dataset Name",
        value=state.card_json["summary"].get("dataset_name",""),
        key="dataset_name_input"
    )

    st.markdown("#### Dataset Description")
    state.card_json["summary"]["dataset_description"] = st.text_area(
        "Dataset Description",
        value=state.card_json["summary"].get("dataset_description",""),
        key="dataset_description_input"
    )

    st.markdown("#### Dataset Link")
    state.card_json["summary"]["dataset_link"] = st.text_input(
        "Dataset Link",
        value=state.card_json["summary"].get("dataset_link",""),
        key="dataset_link_input"
    )

    st.markdown("#### Data Card Authors")

    roles = ["Owner", "Contributor", "Manager"]

    if "datacard_authors" not in state.card_json["summary"]:
        state.card_json["summary"]["datacard_authors"] = [{"name": "", "team": "", "role": roles[0]}]

    members = state.card_json["summary"]["datacard_authors"]

    for i, member in enumerate(members):
        with st.container(border=True):
            st.caption(f"Person {i + 1}")
            col1, col2, col3 = st.columns(3)

            with col1:
                member["name"] = st.text_input("Name", value=member["name"], key=f"member_name_{i}")
            with col2:
                member["team"] = st.text_input("Team", value=member["team"], key=f"member_team_{i}")
            with col3:
                member["role"] = st.selectbox(
                    "Role", roles,
                    index=roles.index(member["role"]),
                    key=f"member_role_{i}"
                )

            if len(members) > 1:
                if st.button("Remove", key=f"member_remove_{i}"):
                    members.pop(i)
                    st.rerun()

    if st.button("+ Add person", key="member_add"):
        members.append({"name": "", "team": "", "role": roles[0]})
        st.rerun()

def show_authorship_tab():
    if "authorship" not in state.card_json:
        state.card_json["authorship"] = {}

    if "publishers" not in state.card_json["authorship"]:
        state.card_json["authorship"]["publishers"] = [{"publishing_organizations": [""], "industry_types": [""], "contact_details": [""]}]

    st.markdown("### Authorship")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_dataset_overview_tab():
    if "dataset_overview" not in state.card_json:
        state.card_json["dataset_overview"] = {"data_subjects": []}

    st.markdown("### Dataset Overview")

    st.markdown("#### Data Subjects")

    if "data_subjects_options" not in state:
        state.data_subjects_options = [
            "Sensitive Data about people",
            "Non-Sensitive Data about people",
            "Data about natural phenomena",
            "Data about places and objects",
            "Synthetically generated data",
            "Data about systems or products and their behaviors",
            "Unknown"
        ]

    state.card_json["dataset_overview"]["data_subjects"] = st.multiselect(
        "Data Subjects (select or type to add custom)",
        options=state.data_subjects_options,
        default=state.card_json["dataset_overview"]["data_subjects"],
    )

    custom = st.text_input("Add custom data subject", placeholder="Type and press Enter")

    if custom and custom not in state.data_subjects_options:
        state.data_subjects_options.append(custom)
        st.rerun()

    st.markdown("#### Dataset Snapshot")

    if "dataset_snapshot" not in state.card_json["dataset_overview"]:
        state.card_json["dataset_overview"]["dataset_snapshot"] = get_dataset_snapshot(state)

    st.table(
        state.card_json["dataset_overview"]["dataset_snapshot"],
        width='stretch'
    )

    show_caption(
        state.card_json["dataset_overview"]["dataset_snapshot"],
        "Caption for the dataset snapshot (optional)",
        "dataset_snapshot_caption_input"
    )
    show_notes(
        state.card_json["dataset_overview"]["dataset_snapshot"],
        "Notes about the dataset snapshot (optional)",
        "dataset_snapshot_notes_input"
    )

    st.markdown("#### Content Description")
    if "content_description" not in state.card_json["dataset_overview"]:
        state.card_json["dataset_overview"]["content_description"] = {"description": "", "notes": ""}
    state.card_json["dataset_overview"]["content_description"]["description"] = st.text_area(
        "Content Description",
        placeholder="Summarize here. Include links if available.",
        value=state.card_json["dataset_overview"]["content_description"]["description"],
        key="content_description_input"
    )
    show_notes(
        state.card_json["dataset_overview"]["content_description"],
        "Notes about the content description (optional)",
        "content_description_notes_input"
    )

    st.markdown("#### Description Statistics")
    if "description_statistics" not in state.card_json["dataset_overview"]:
        state.card_json["dataset_overview"]["description_statistics"] = get_description_statistics(state)

    st.table(
        state.card_json["dataset_overview"]["description_statistics"]["features"],
        width='stretch'
    )

    show_caption(
        state.card_json["dataset_overview"]["description_statistics"],
        "Caption for the description statistics (optional)",
        "description_statistics_caption_input"
    )
    show_notes(
        state.card_json["dataset_overview"]["description_statistics"],
        "Notes about the description statistics (optional)",
        "description_statistics_notes_input"
    )


def show_example_of_data_points_tab():
    if "example_of_data_points" not in state.card_json:
        state.card_json["example_of_data_points"] = {}
    st.markdown("### Example of Data Points")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_motivations_intentions_tab():
    if "motivations_intentions" not in state.card_json:
        state.card_json["motivations_intentions"] = {}
    st.markdown("### Motivations & Intentions")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_access_retention_wipeout_tab():
    if "access_retention_wipeout" not in state.card_json:
        state.card_json["access_retention_wipeout"] = {}
    st.markdown("### Access, Retention & Wipeout")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_provenance_tab():
    if "provenance" not in state.card_json:
        state.card_json["provenance"] = {}
    st.markdown("### Provenance")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_human_and_other_sensitive_attributes_tab():
    if "human_and_other_sensitive_attributes" not in state.card_json:
        state.card_json["human_and_other_sensitive_attributes"] = {}
    st.markdown("### Human and Other Sensitive Attributes")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_extended_use_tab():
    if "extended_use" not in state.card_json:
        state.card_json["extended_use"] = {}
    st.markdown("### Extended Use")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_transformations_tab():
    if "transformations" not in state.card_json:
        state.card_json["transformations"] = {}
    st.markdown("### Transformations")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_annotations_labeling_tab():
    if "annotations_labeling" not in state.card_json:
        state.card_json["annotations_labeling"] = {}
    st.markdown("### Annotations & Labeling")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_validation_types_tab():
    if "validation_types" not in state.card_json:
        state.card_json["validation_types"] = {}
    st.markdown("### Validation Types")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_sampling_methods_tab():
    if "sampling_methods" not in state.card_json:
        state.card_json["sampling_methods"] = {}
    st.markdown("### Sampling Methods")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_known_applications_benchmarks_tab():
    if "known_applications_benchmarks" not in state.card_json:
        state.card_json["known_applications_benchmarks"] = {}
    st.markdown("### Known Applications & Benchmarks")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_terms_of_art_tab():
    if "terms_of_art" not in state.card_json:
        state.card_json["terms_of_art"] = {}
    st.markdown("### Terms of Art")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_reflections_on_data_tab():
    if "reflections_on_data" not in state.card_json:
        state.card_json["reflections_on_data"] = {}
    st.markdown("### Reflections on Data")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_data_card_editor():
    st.title("Data Card Editor")
    (summary_tab, authorship_tab, dataset_overview_tab, example_of_data_points_tab,
        motivations_intentions_tab, access_retention_wipeout_tab, provenance_tab,
        human_and_other_sensitive_attributes_tab, extended_use_tab, transformations_tab,
        annotations_labeling_tab, validation_types_tab, sampling_methods_tab,
        known_applications_benchmarks_tab, terms_of_art_tab,
        reflections_on_data_tab) = st.tabs([
        "Summary", "Authorship", "Dataset Overview", "Example of Data Points",
        "Motivations & Intentions", "Access, Retention & Wipeout", "Provenance",
        "Human and Other Sensitive Attributes", "Extended Use", "Transformations",
        "Annotations & Labeling", "Validation Types", "Sampling Methods",
        "Known Applications & Benchmarks", "Terms of Art", "Reflections on Data"
    ])

    with summary_tab:
        show_summary_tab()
    with authorship_tab:
        show_authorship_tab()
    with dataset_overview_tab:
        show_dataset_overview_tab()
    with example_of_data_points_tab:
        show_example_of_data_points_tab()
    with motivations_intentions_tab:
        show_motivations_intentions_tab()
    with access_retention_wipeout_tab:
        show_access_retention_wipeout_tab()
    with provenance_tab:
        show_provenance_tab()
    with human_and_other_sensitive_attributes_tab:
        show_human_and_other_sensitive_attributes_tab()
    with extended_use_tab:
        show_extended_use_tab()
    with transformations_tab:
        show_transformations_tab()
    with annotations_labeling_tab:
        show_annotations_labeling_tab()
    with validation_types_tab:
        show_validation_types_tab()
    with sampling_methods_tab:
        show_sampling_methods_tab()
    with known_applications_benchmarks_tab:
        show_known_applications_benchmarks_tab()
    with terms_of_art_tab:
        show_terms_of_art_tab()
    with reflections_on_data_tab:
        show_reflections_on_data_tab()
