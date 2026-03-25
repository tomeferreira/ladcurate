import streamlit as st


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
        st.markdown("### Summary")
    with authorship_tab:
        st.markdown("### Authorship")
    with dataset_overview_tab:
        st.markdown("### Dataset Overview")
    with example_of_data_points_tab:
        st.markdown("### Example of Data Points")
    with motivations_intentions_tab:
        st.markdown("### Motivations & Intentions")
    with access_retention_wipeout_tab:
        st.markdown("### Access, Retention & Wipeout")
    with provenance_tab:
        st.markdown("### Provenance")
    with human_and_other_sensitive_attributes_tab:
        st.markdown("### Human and Other Sensitive Attributes")
    with extended_use_tab:
        st.markdown("### Extended Use")
    with transformations_tab:
        st.markdown("### Transformations")
    with annotations_labeling_tab:
        st.markdown("### Annotations & Labeling")
    with validation_types_tab:
        st.markdown("### Validation Types")
    with sampling_methods_tab:
        st.markdown("### Sampling Methods")
    with known_applications_benchmarks_tab:
        st.markdown("### Known Applications & Benchmarks")
    with terms_of_art_tab:
        st.markdown("### Terms of Art")
    with reflections_on_data_tab:
        st.markdown("### Reflections on Data")
