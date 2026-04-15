import streamlit as st
import logging

from components.caption_notes import show_caption, show_notes

log = logging.getLogger("streamlit_app")
state = st.session_state

### HELPETS ###



### TABS CONTENT ###

def show_summary_tab():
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

    members = state.card_json["summary"]["datacard_authors"]

    for i, member in enumerate(members):
        with st.container(border=True):
            st.caption(f"Member {i + 1}")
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
                    log.info("[Data Card Editor] Removing member: %s", member)
                    members.pop(i)
                    st.rerun()

    if st.button("+ Add member", key="member_add"):
        log.info("[Data Card Editor] Adding a member")
        members.append({"name": "", "team": "", "role": roles[0]})
        st.rerun()

def show_authorship_tab():
    st.markdown("### Authorship")

    st.markdown("#### Publishers")

    st.markdown("**Publishing Organization(s)**")

    orgs = st.text_input(
        "Publisher Organization(s) (separate multiple organizations with a ';')",
        value="; ".join(
            publisher
            for publisher in state.card_json["authorship"]["publishers"].get(
                "publishing_organizations", ""
            )
        ),
        key="publishers_input"
    )

    state.card_json["authorship"]["publishers"]["publishing_organizations"] = (
        orgs.replace(" ","").split(";") if orgs else []
    )

    st.markdown("**Industry Type(s)**")

    options = [
        "Corporate - Tech",
        "Corporate - Non-Tech (please specify)",
        "Academic - Tech",
        "Academic - Non-Tech (please specify)",
        "Not-for-profit - Tech",
        "Not-for-profit - Non-Tech (please specify)",
        "Individual (please specify)",
        "Others (please specify)"
    ]

    selected_industries = st.multiselect(
        "Select **all applicable** industry types to which the publishing organizations belong:",
        options=options,
        default=state.card_json["authorship"]["publishers"].get("industry_types", []).keys()
    )

    state.card_json["authorship"]["publishers"]["industry_types"] = {
        industry: state.card_json["authorship"]["publishers"]["industry_types"].get(industry, "")
        for industry in selected_industries
    }

    for option in state.card_json["authorship"]["publishers"]["industry_types"]:
        if "(please specify)" in option:
            state.card_json["authorship"]["publishers"]["industry_types"][option] = st.text_input(
                f"Details for: {option}",
                value=state.card_json["authorship"]["publishers"]["industry_types"][option],
                key=f"spec_{option}"
            )

    st.markdown("**Contact Detail(s)**")
    with st.container(border=True):
        state.card_json["authorship"]["publishers"]["contact_details"]["publishing_poc"] = (
            st.text_input(
                "Publishing POC",
                value=state.card_json["authorship"]["publishers"]["contact_details"].get(
                    "publishing_poc",""
                ),
                key="publisher_poc_input"
            )
        )

        state.card_json["authorship"]["publishers"]["contact_details"]["affiliation"] = (
            st.text_input(
                "Affiliation",
                value=state.card_json["authorship"]["publishers"]["contact_details"].get(
                    "affiliation",""
                ),
                key="publisher_poc_affiliation_input"
            )
        )

        state.card_json["authorship"]["publishers"]["contact_details"]["contact"] = st.text_input(
            "Contact",
            value=state.card_json["authorship"]["publishers"]["contact_details"].get(
                "contact",""
            ),
            key="publisher_poc_contact_input"
        )

        state.card_json["authorship"]["publishers"]["contact_details"]["mailing_list"] = (
            st.text_input(
                "Mailing List",
                value=state.card_json["authorship"]["publishers"]["contact_details"].get(
                    "mailing_list",""
                ),
                key="publisher_poc_mailing_list_input"
            )
        )

        state.card_json["authorship"]["publishers"]["contact_details"]["website"] = st.text_input(
            "Website",
            value=state.card_json["authorship"]["publishers"]["contact_details"].get(
                "website",""
            ),
            key="publisher_poc_website_input"
        )

    st.markdown("#### Dataset Owners")

    st.markdown("**Team(s)**")

    teams = st.text_input(
        "Provide the names of the groups or team(s) that own the dataset (separated with a ';')",
        value="; ".join(
            publisher
            for publisher in state.card_json["authorship"]["dataset_owners"].get(
                "teams",""
            )
        ),
        key="teams_input"
    )

    state.card_json["authorship"]["dataset_owners"]["teams"] = (
        teams.replace(" ","").split(";") if teams else []
    )

    st.markdown("**Contact Detail(s)**")

    with st.container(border=True):
        owners = st.text_input(
            "Provide the names of the dataset owners (separated with a ';')",
            value="; ".join(
                publisher
                for publisher in state.card_json["authorship"]["dataset_owners"]["contact_details"].get(
                    "dataset_owners",""
                )
            ),
            key="owners_input"
        )

        state.card_json["authorship"]["dataset_owners"]["contact_details"]["dataset_owners"] = (
            owners.replace(" ","").split(";") if owners else []
        )

        state.card_json["authorship"]["dataset_owners"]["contact_details"]["affiliation"] = (
            st.text_input(
                "Provide the affiliation of the dataset owners",
                value=state.card_json["authorship"]["dataset_owners"]["contact_details"].get(
                    "affiliation",""
                ),
                key="dataset_owners_affiliation_input"
            )
        )

        state.card_json["authorship"]["dataset_owners"]["contact_details"]["contact"] = (
            st.text_input(
                "Provide the email of the dataset owner",
                value=state.card_json["authorship"]["dataset_owners"]["contact_details"].get(
                    "contact",""
                ),
                key="dataset_owners_contact_input"
            )
        )

        state.card_json["authorship"]["dataset_owners"]["contact_details"]["group_email"] = (
            st.text_input(
                "Provide a link to the mailing-list@server.com for the dataset owner team",
                value=state.card_json["authorship"]["dataset_owners"]["contact_details"].get(
                    "group_email",""
                ),
                key="dataset_owners_group_email_input"
            )
        )

        state.card_json["authorship"]["dataset_owners"]["contact_details"]["website"] = (
            st.text_input(
                "Provide a link to the website of the dataset owner team",
                value=state.card_json["authorship"]["dataset_owners"]["contact_details"].get(
                    "website",""
                ),
                key="dataset_owners_website_input"
            )
        )

    st.markdown("**Author(s)**")

    authors = state.card_json["authorship"]["dataset_owners"]["authors"]

    for i, author in enumerate(authors):
        with st.container(border=True):
            st.caption(f"Author {i + 1}")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                author["name"] = st.text_input(
                    "Name", value=author["name"], key=f"author_name_{i}"
                )
            with col2:
                author["title"] = st.text_input(
                    "Team", value=author["title"], key=f"author_title_{i}"
                )
            with col3:
                author["affiliation"] = st.text_input(
                    "Affiliation", value=author["affiliation"], key=f"author_affiliation_{i}"
                )
            with col4:
                author["year"] = st.text_input(
                    "Year", value=str(author["year"]), key=f"author_year_{i}"
                )

            if len(authors) > 1:
                if st.button("Remove", key=f"author_remove_{i}"):
                    log.info("[Data Card Editor] Removing author: %s", author)
                    authors.pop(i)
                    st.rerun()

    if st.button("+ Add author", key="author_add"):
        log.info("[Data Card Editor] Adding a member")
        authors.append({"name": "", "title": "", "affiliation": "", "year": 2026})
        st.rerun()

    st.markdown("#### Funding Sources")

    st.markdown("**Institution(s)**")
    institutions = st.text_input(
        "Provide the names of the funding institution(s) (separated with a ';')",
        value="; ".join(institution for institution in state.card_json["authorship"]["funding_sources"].get("institutions","")),
        key="institutions_input"
    )
    state.card_json["authorship"]["funding_sources"]["institutions"] = institutions.replace(" ","").split(";") if institutions else []

    state.card_json["authorship"]["funding_sources"]["funding_or_grant_summaries"] = st.text_area(
        "Provide a short summary of programs or projects that may have funded the creation, collection, or curation of the dataset.",
        value=state.card_json["authorship"]["funding_sources"].get("funding_or_grant_summaries",""),
        key="funding_summaries_input"
    )

    show_notes(
        state.card_json["authorship"]["funding_sources"],
        "Use notes to capture any other relevant information or considerations. (optional)",
        "funding_sources_notes_input"
    )

def show_dataset_overview_tab():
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
        log.info("[Data Card Editor] Adding custom data subject: %s", custom)
        state.data_subjects_options.append(custom)
        st.rerun()

    st.markdown("#### Dataset Snapshot")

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

    st.markdown("#### NOT YET FULLY IMPLEMENTED!")

def show_example_of_data_points_tab():
    st.markdown("### Example of Data Points")

    st.markdown("#### Primary Data Modality")

    if "data_modality_options" not in state:
        state.data_modality_options = [
            "Image Data",
            "Text Data",
            "Tabular Data",
            "Audio Data",
            "Video Data",
            "Time Series",
            "Graph Data",
            "Geospatial Data",
            "Unknown"
        ]

    current_value = state.card_json["example_of_data_points"]["primary_data_modality"]

    state.card_json["example_of_data_points"]["primary_data_modality"] = st.selectbox(
        "Primary Data Modality",
        options=state.data_modality_options,
        index=state.data_modality_options.index(current_value) if current_value in state.data_modality_options \
            else 0,
    )

    custom = st.text_input(
        "Add custom data subject (in case of Multimodel enter the modalities as a custom entry)",
        placeholder="Type and press Enter"
    )

    if custom and custom not in state.data_modality_options:
        log.info("[Data Card Editor] Adding custom data modality: %s", custom)
        state.data_modality_options.append(custom)
        st.rerun()

    st.markdown("#### NOT YET FULLY IMPLEMENTED!")

def show_motivations_intentions_tab():
    st.markdown("### Motivations & Intentions")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_access_retention_wipeout_tab():
    st.markdown("### Access, Retention & Wipeout")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_provenance_tab():
    st.markdown("### Provenance")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_human_and_other_sensitive_attributes_tab():
    st.markdown("### Human and Other Sensitive Attributes")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_extended_use_tab():
    st.markdown("### Extended Use")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_transformations_tab():
    st.markdown("### Transformations")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_annotations_labeling_tab():
    st.markdown("### Annotations & Labeling")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_validation_types_tab():
    st.markdown("### Validation Types")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_sampling_methods_tab():
    st.markdown("### Sampling Methods")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_known_applications_benchmarks_tab():
    st.markdown("### Known Applications & Benchmarks")
    st.markdown("#### NOT YET IMPLEMENTED!")

def show_terms_of_art_tab():
    st.markdown("### Terms of Art")

    terms = state.card_json["terms_of_art"]

    for i, term in enumerate(terms):
        with st.container(border=True):
            st.caption(f"Term of Art {i + 1}")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                term["term"] = st.text_input(
                    "Term",
                    value=term["term"],
                    key=f"term_of_art_{i}"
                )
            with col2:
                term["definition"] = st.text_input(
                    "Definition",
                    value=term["definition"],
                    key=f"term_of_art_definition_{i}"
                )
            with col3:
                term["source"] = st.text_input(
                    "Source",
                    value=term["source"],
                    key=f"term_of_art_source_{i}"
                )
            with col4:
                term["interpretation"] = st.text_input(
                    "Interpretation",
                    value=term["interpretation"],
                    key=f"term_of_art_interpretation_{i}"
                )

            if len(term) > 1:
                if st.button("Remove", key=f"term_remove_{i}"):
                    log.info("[Data Card Editor] Removing term of art: %s", term)
                    term.pop(i)
                    st.rerun()

    if st.button("+ Add term of art", key="term_add"):
        log.info("[Data Card Editor] Adding a term of art")
        terms.append({"term": "", "definition": "", "source": "", "interpretation": ""})
        st.rerun()

def show_reflections_on_data_tab():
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
