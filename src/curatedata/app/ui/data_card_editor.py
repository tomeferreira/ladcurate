import streamlit as st
import logging
import pandas as pd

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

    st.markdown("**Data Subjects**")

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

    card_overview = state.card_json["dataset_overview"]

    card_overview["data_subjects"] = st.multiselect(
        "Select ***all applicable*** subjects contained the dataset",
        options=state.data_subjects_options,
        default=card_overview["data_subjects"],
    )

    custom = st.text_input("Add custom data subject", placeholder="Type and press Enter")

    if custom and custom not in state.data_subjects_options:
        log.info("[Data Card Editor] Adding custom data subject: %s", custom)
        state.data_subjects_options.append(custom)
        st.rerun()

    st.markdown("**Dataset Snapshot**")

    st.table(
        card_overview["dataset_snapshot"],
        width='stretch'
    )

    show_caption(
        card_overview["dataset_snapshot"],
        "Caption for the dataset snapshot (optional)",
        "dataset_snapshot_caption_input"
    )
    show_notes(
        card_overview["dataset_snapshot"],
        ("Include relevant information, considerations, "
         "and links to table(s) with more detailed breakdowns. (optional)"),
        "dataset_snapshot_notes_input"
    )

    st.markdown("**Content Description**")
    card_overview["content_description"]["description"] = st.text_area(
        "Provide a short description of the content in a data point:",
        value=card_overview["content_description"]["description"],
        key="content_description_input"
    )
    show_notes(
        card_overview["content_description"],
        "Notes about the content description (optional)",
        "content_description_notes_input"
    )

    st.markdown("**Description Statistics**")

    st.table(
        card_overview["description_statistics"]["features"],
        width='stretch'
    )

    show_caption(
        card_overview["description_statistics"],
        "Caption for the description statistics (optional)",
        "description_statistics_caption_input"
    )
    show_notes(
        card_overview["description_statistics"],
        ("Use additional notes to capture any other relevant "
         "information or considerations. (optional)"),
        "description_statistics_notes_input"
    )

    st.markdown("#### Sensitivity of Data")

    card_sensitivity = card_overview["sensitivity_of_data"]

    st.markdown("**Sensitivity Type(s)**")

    if "sensitivity_options" not in state:
        state.sensitivity_options = [
            "User Content",
            "User Metadata",
            "User Activity Data",
            "Identifiable Data",
            "S/PII",
            "Business Data",
            "Employee Data",
            "Pseudonymous Data",
            "Anonymous Data",
            "Health Data",
            "Children's Data",
            "None"
        ]

    card_sensitivity["sensitivity_types"] = (
        st.multiselect(
            "Select ***all applicable*** data types present in the dataset",
            options=state.sensitivity_options,
            default=card_sensitivity["sensitivity_types"],
        )
    )

    custom = st.text_input("Add custom type", placeholder="Type and press Enter")

    if custom and custom not in state.sensitivity_options:
        log.info("[Data Card Editor] Adding custom data type: %s", custom)
        state.sensitivity_options.append(custom)
        st.rerun()

    intentional_fields=card_sensitivity["fields_with_sensitive_data"]["intentionally_collected"]
    unintentional_fields=card_sensitivity["fields_with_sensitive_data"]["unintentionally_collected"]

    st.markdown("**Intentionally Collected Sensitive Data**")

    with st.container(border=True):
        st.markdown("S/PII were collected as part of the dataset creation process.")

        for i, field in enumerate(intentional_fields):
            col1, col2 = st.columns(2)
            with col1:
                field["field_name"] = st.text_input(
                    "Field Name",
                    value=field["field_name"],
                    key=f"intentionally_collected_field_name_{i}"
                )
            with col2:
                field["description"] = st.text_input(
                    "Type of S/PII",
                    value=field["description"],
                    key=f"intentionally_collected_description_{i}"
                )

        if st.button("+ Add field", key="intentionally_collected_add"):
            intentional_fields.append({"field_name": "", "description": ""})
            st.rerun()

    with st.container(border=True):
        st.markdown("S/PII were not explicitly collected as a part of the dataset creation"
                    " process but can be inferred using additional methods.")

        for i, field in enumerate(unintentional_fields):
            col1, col2 = st.columns(2)
            with col1:
                field["field_name"] = st.text_input(
                    "Field Name",
                    value=field["field_name"],
                    key=f"unintentionally_collected_field_name_{i}"
                )
            with col2:
                field["description"] = st.text_input(
                    "Type of S/PII",
                    value=field["description"],
                    key=f"unintentionally_collected_description_{i}"
                )

        if st.button("+ Add field", key="unintentionally_collected_add"):
            unintentional_fields.append({"field_name": "", "description": ""})
            st.rerun()

    show_notes(
        card_sensitivity["fields_with_sensitive_data"],
        "Use additional notes to capture any other relevant information or considerations.",
        "fields_with_sensitive_data_notes_input"
    )

    st.markdown("**Security and Privacy Handling**")

    card_sensitivity["security_and_privacy_handling"]["summary_methods"] = st.text_area(
        "Summarize the measures or steps to handle sensitive data in this dataset.",
        value=card_sensitivity["security_and_privacy_handling"]["summary_methods"],
        key="security_and_privacy_handling_input"
    )

    show_notes(
        card_sensitivity["security_and_privacy_handling"],
        "Use additional notes to capture any other relevant information or considerations.",
        "security_and_privacy_handling_notes_input"
    )

    st.markdown("**Risk Type(s)**")

    if "risk_type_options" not in state:
        state.risk_type_options = [
            "Direct Risk",
            "Indirect Risk",
            "Residual Risk",
            "No Known Risks"
        ]

    card_sensitivity["risk_types"] = (
        st.multiselect(
            "Select ***all applicable*** risk types present in the dataset",
            options=state.risk_type_options,
            default=card_sensitivity["risk_types"],
        )
    )

    custom = st.text_input(
        "Add custom type",
        placeholder="Type and press Enter",
        key="custom_risk_type_input"
    )

    if custom and custom not in state.risk_type_options:
        log.info("[Data Card Editor] Adding custom risk type: %s", custom)
        state.risk_type_options.append(custom)
        st.rerun()

    st.markdown("**Supplemental Link(s)**")

    with st.container(border=True):
        st.markdown(
            "Provide link(s) for documentation pertaining to sensitive data in the dataset:"
        )
        supplemental_links = card_sensitivity["supplemental_links"]
        for i, link in enumerate(supplemental_links):
            col1, col2 = st.columns(2)
            with col1:
                link["name"] = st.text_input(
                    "Link Name or Document Type",
                    value=link["name"],
                    key=f"sensitivity_supplemental_link_{i}"
                )
            with col2:
                link["link"] = st.text_input(
                    "Link",
                    value=link["link"],
                    key=f"sensitivity_supplemental_link_description_{i}"
                )

        if st.button("+ Add link", key="link_add"):
            supplemental_links.append({"name": "", "link": ""})
            st.rerun()

    st.markdown("**Risk(s) and mitigation(s)**")

    card_sensitivity["risks_and_mitigations"]["summary"] = st.text_area(
        ("Summarize the steps taken to identify and "
         "mitigate risks from PII or sensitive information."),
        value=card_sensitivity["risks_and_mitigations"]["summary"],
        key="risks_and_mitigations_summary_input"
    )

    with st.container(border=True):
        risks_and_mitigations = card_sensitivity["risks_and_mitigations"]["risk_entries"]
        for i, entry in enumerate(risks_and_mitigations):
            col1, col2 = st.columns(2)
            with col1:
                entry["risk"] = st.text_input(
                    "Risk type",
                    value=entry["risk"],
                    key=f"risk_{i}"
                )
            with col2:
                entry["mitigation"] = st.text_input(
                    "Description + Mitigations",
                    value=entry["mitigation"],
                    key=f"mitigation_{i}"
                )
        if st.button("+ Add risk/mitigation", key="risk_mitigation_add"):
            risks_and_mitigations.append({"risk": "", "mitigation": ""})
            st.rerun()

    show_notes(
        card_sensitivity["risks_and_mitigations"],
        "Use additional notes to capture any other relevant information or considerations.",
        "risks_and_mitigations_notes_input"
    )

    st.markdown("#### Dataset Version and Maintenance")

    card_maintenence = card_overview["dataset_version_and_maintenance"]

    st.markdown("**Maintenance Status**")

    maintenance_status_options = [
        ("**Regularly Updated** - New versions of the dataset have been or will continue "
         "to be made available."),
        ("**Actively Maintained** - No new versions will be made available, but this dataset "
         "will be actively maintained, including but not limited to updates to the data."),
        ("**Limited Maintenance** - The data will not be updated, but any technical issues "
         "will be addressed."),
        "**Deprecated** - This dataset is obsolete or is no longer being maintained."
    ]

    card_maintenence["maintenance_status"] = st.selectbox(
        "Select **one:**",
        options=maintenance_status_options,
        index=maintenance_status_options.index(
            card_maintenence["maintenance_status"]
            )
            if card_maintenence["maintenance_status"] in maintenance_status_options
            else 0,
        key="maintenance_status_input"
    )

    st.markdown("**Version Details**")
    with st.container(border=True):
        st.markdown("Provide details about **this** version of the dataset")
        card_maintenence["version_details"]["current_version"] = st.text_input(
            "Version",
            value=card_maintenence["version_details"]["current_version"],
            key="current_version_input"
        )

        card_maintenence["version_details"]["last_updated"] = st.text_input(
            "Last Updated Date",
            value=card_maintenence["version_details"]["last_updated"],
            key="last_updated_input"
        )

        card_maintenence["version_details"]["release_date"] = st.text_input(
            "Release Date",
            value=card_maintenence["version_details"]["release_date"],
            key="release_date_input"
        )

    st.markdown("**Maintenance Plan**")
    with st.container(border=True):
        st.markdown("Summarize the maintenance plan for the dataset:")
        card_maintenence["maintenance_plan"]["summary"] = st.text_area(
            "Summarize here. Include links and metrics where applicable.",
            value=card_maintenence["maintenance_plan"]["summary"],
            key="maintenance_plan_summary_input"
        )

        card_maintenence["maintenance_plan"]["versioning"] = st.text_area(
            ("Versioning - Summarize here. Include information about criteria for "
             "versioning the dataset."),
            value=card_maintenence["maintenance_plan"]["versioning"],
            key="maintenance_plan_versioning_input"
        )

        card_maintenence["maintenance_plan"]["updates"] = st.text_area(
            ("Updates - Summarize here. Include information about criteria for refreshing "
             "or updating the dataset."),
            value=card_maintenence["maintenance_plan"]["updates"],
            key="maintenance_plan_updates_input"
        )

        card_maintenence["maintenance_plan"]["errors"] = st.text_area(
            ("Errors - Summarize here. Include information about criteria for refreshing "
             "or updating the dataset."),
            value=card_maintenence["maintenance_plan"]["errors"],
            key="maintenance_plan_errors_input"
        )

        card_maintenence["maintenance_plan"]["feedback"] = st.text_area(
            ("Feedback = Summarize here. Include information about how to submit feedback "
             "or issues about the dataset."),
            value=card_maintenence["maintenance_plan"]["feedback"],
            key="maintenance_plan_feedback_input"
        )

        show_notes(
            card_maintenence["maintenance_plan"],
            "Use additional notes to capture any other relevant information or considerations.",
            "maintenance_plan_notes_input"
        )

    st.markdown("**Next Planned Update(s)**")
    with st.container(border=True):
        st.markdown("Provide details about the next planned update:")
        card_maintenence["next_planned_updates"]["version_affected"] = st.text_input(
            "Version Affected",
            value=card_maintenence["next_planned_updates"]["version_affected"],
            key="next_planned_update_version_affected_input"
        )

        card_maintenence["next_planned_updates"]["next_data_update"] = st.text_area(
            "Next Data Update",
            value=card_maintenence["next_planned_updates"]["next_data_update"],
            key="next_planned_update_next_data_update_input"
        )

        card_maintenence["next_planned_updates"]["next_version"] = st.text_area(
            "Next Version",
            value=card_maintenence["next_planned_updates"]["next_version"],
            key="next_planned_update_next_version_input"
        )

        card_maintenence["next_planned_updates"]["next_version_update"] = st.text_input(
            "Next Version Update",
            value=card_maintenence["next_planned_updates"]["next_version_update"],
            key="next_planned_update_next_version_update_input"
        )

    st.markdown("**Expected Change(s)**")
    with st.container(border=True):
        st.markdown("Summarize the expected changes in the next planned update:")
        card_maintenence["expected_changes"]["updates_to_data"] = st.text_area(
            "Updates to Data - Summarize here. Include links as appropriate.", 
            # , charts, and visualizations as appropriate - NOT YET IMPLEMENTED
            value=card_maintenence["expected_changes"]["updates_to_data"],
            key="expected_changes_updates_to_data_input"
        )
        card_maintenence["expected_changes"]["updates_to_dataset"] = st.text_area(
            "Updates to Dataset - Summarize here. Include links as appropriate.",
            # , charts, and visualizations as appropriate - NOT YET IMPLEMENTED
            value=card_maintenence["expected_changes"]["updates_to_dataset"],
            key="expected_changes_updates_to_dataset_input"
        )

        show_notes(
            card_maintenence["expected_changes"],
            "Use additional notes to capture any other relevant information or considerations.",
            "expected_changes_notes_input"
        )

def show_example_of_data_points_tab():
    st.markdown("### Example of Data Points")

    st.markdown("**Primary Data Modality**")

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
        "Select **one**:",
        options=state.data_modality_options,
        index=state.data_modality_options.index(current_value)
                if current_value in state.data_modality_options \
                else 2, # default to Tabular Data if current value is not in options
        key="primary_data_modality_input"
    )

    custom = st.text_input(
        "Add custom data subject (in case of Multimodel enter the modalities as a custom entry)",
        placeholder="Type and press Enter"
    )

    if custom and custom not in state.data_modality_options:
        log.info("[Data Card Editor] Adding custom data modality: %s", custom)
        state.data_modality_options.append(custom)
        st.rerun()

    st.markdown("**Sampling of Data Points**")

    with st.container(border=True):
        st.markdown("Provide link(s) to data points or exploratory demos:")
        sampling_links = state.card_json["example_of_data_points"]["sampling_of_data_points"]

        for i, link in enumerate(sampling_links):
            col1, col2, col3 = st.columns([2, 4, 1])
            with col1:
                link["label"] = st.text_input(
                    "Label", value=link["label"], key=f"sampling_label_{i}"
                )
            with col2:
                link["url"] = st.text_input(
                    "URL", value=link["url"], key=f"sampling_url_{i}"
                )
            with col3:
                st.write("")
                st.write("")
                if len(sampling_links) > 1:
                    if st.button("Remove", key=f"sampling_remove_{i}"):
                        sampling_links.pop(i)
                        st.rerun()

        if st.button("+ Add link", key="sampling_add"):
            sampling_links.append({"label": "", "url": ""})
            st.rerun()

    st.markdown("**Data Fields**")

    state.card_json["example_of_data_points"]["data_fields"]["fields"] = st.data_editor(
        state.card_json["example_of_data_points"]["data_fields"]["fields"],
        column_config={
            "field_name": st.column_config.TextColumn("Field Name", width="small"),
            "field_type": st.column_config.TextColumn("Type", width="small"),
            "field_description": st.column_config.TextColumn("Description", width="large"),
        },
        width="stretch",
        hide_index=True
    )

    show_caption(
        state.card_json["example_of_data_points"]["data_fields"],
        "Caption for the data fields (optional)",
        "data_fields_caption_input"
    )

    show_notes(
        state.card_json["example_of_data_points"]["data_fields"],
        ("Use additional notes to capture any other relevant information or considerations"
         " about the data fields. (optional)"),
        "data_fields_notes_input"
    )

    st.markdown("**Data Point(s)**")

    df = state.df
    options = [None] + list(df.index)

    st.dataframe(
        state.df,
        width='stretch'
    )

    st.markdown("**Typical Data Point(s)**")

    saved_typical = state.card_json["example_of_data_points"]["atypical_data_point"].get("example")

    if saved_typical:
        matches_typical = df.index[df.eq(pd.Series(saved_typical)).all(axis=1)].tolist()
        saved_idx_typical = matches_typical[0] if matches_typical else None
    else:
        saved_idx_typical = None

    default_pos_typical = options.index(saved_idx_typical) if saved_idx_typical in options else 0

    typical_idx = st.selectbox(
        "Select a typical data point",
        options=[None] + list(df.index),
        format_func=lambda i: "None" if i is None else f"Row {i}",
        index=default_pos_typical,
        key="typical_data_point_idx"
    )

    state.card_json["example_of_data_points"]["typical_data_point"]["example"] = (
        df.loc[typical_idx].to_dict() if typical_idx in df.index else {}
    )

    st.dataframe(df.loc[[typical_idx]], width='stretch', hide_index=True)

    state.card_json["example_of_data_points"]["typical_data_point"]["summary"] = st.text_area(
        "Describe what makes the point typical.",
        value=state.card_json["example_of_data_points"]["typical_data_point"]["summary"],
        key="typical_data_point_summary_input"
    )

    show_notes(
        state.card_json["example_of_data_points"]["typical_data_point"],
        ("Use additional notes to capture any other relevant information "
         "or considerations (optional)"),
        "typical_data_point_notes_input"
    )

    st.markdown("**Atypical Data Point(s)**")

    saved_atypical = state.card_json["example_of_data_points"]["atypical_data_point"].get("example")

    if saved_atypical:
        matches_atypical = df.index[df.eq(pd.Series(saved_atypical)).all(axis=1)].tolist()
        saved_idx_atypical = matches_atypical[0] if matches_atypical else None
    else:
        saved_idx_atypical = None

    default_pos_atypical = options.index(saved_idx_atypical) if saved_idx_atypical in options else 0

    atypical_idx = st.selectbox(
        "Select an atypical data point",
        options=[None] + list(df.index),
        format_func=lambda i: "None" if i is None else f"Row {i}",
        index=default_pos_atypical,
        key="atypical_data_point_idx"
    )

    if atypical_idx is not None:
        state.card_json["example_of_data_points"]["atypical_data_point"]["example"] = (
            df.loc[atypical_idx].to_dict() if atypical_idx in df.index else {}
        )

        st.dataframe(df.loc[[atypical_idx]], width='stretch', hide_index=True)

    state.card_json["example_of_data_points"]["atypical_data_point"]["summary"] = st.text_area(
        "Describe what makes the point atypical.",
        value=state.card_json["example_of_data_points"]["atypical_data_point"]["summary"],
        key="atypical_data_point_summary_input"
    )

    show_notes(
        state.card_json["example_of_data_points"]["atypical_data_point"],
        ("Use additional notes to capture any other relevant information "
         "or considerations (optional)"),
        "atypical_data_point_notes_input"
    )

def show_motivations_intentions_tab():
    st.markdown("### Motivations & Intentions")

    st.markdown("#### Motivations")

    st.markdown("**Purpose(s)**")

    if "purpose_options" not in state:
        state.purpose_options = [
            "Monitoring",
            "Research",
            "Production"
        ]

    current_value = state.card_json["motivations_intentions"]["motivations"]["purposes"]

    state.card_json["motivations_intentions"]["motivations"]["purposes"] = st.selectbox(
        "Select **one**:",
        options=state.purpose_options,
        index=state.purpose_options.index(current_value)
                if current_value in state.purpose_options \
                else 0,
        key="motivations_purpose_input"
    )

    custom = st.text_input(
        "Add custom purpose",
        placeholder="Type and press Enter",
        key="custom_purpose_input"
    )

    if custom and custom not in state.purpose_options:
        log.info("[Data Card Editor] Adding custom purpose: %s", custom)
        state.purpose_options.append(custom)
        st.rerun()

    st.markdown("**Domain(s) of Application**")

    keywords = st.text_input(
        ("Provide a list of key domains of application that the dataset "
         "has been designed for (separated with a ';')"),
        value="; ".join(state.card_json["motivations_intentions"]["motivations"].get("domains_of_application","")),
        key="domains_of_application_input"
    )

    state.card_json["motivations_intentions"]["motivations"]["domains_of_application"] = (
        keywords.replace(" ","").split(";") if keywords else []
    )

    st.markdown("**Motivating Factor(s)**")

    with st.container(border=True):
        st.markdown("Provide a list of motivating factors that influenced the creation of the dataset:")

        motivating_factors = state.card_json["motivations_intentions"]["motivations"]["motivating_factors"]

        for i, factor in enumerate(motivating_factors):
            st.text_input(
                f"Motivating Factor {i+1}",
                value=factor,
                key=f"motivating_factor_{i}"
            )
            if len(motivating_factors) > 0:
                if st.button("Remove", key=f"motivating_factor_remove_{i}"):
                    log.info("[Data Card Editor] Removing motivating factor: %s", factor)
                    motivating_factors.pop(i)
                    st.rerun()

        if st.button("+ Add motivating factor", key="motivating_factor_add"):
            motivating_factors.append("")
            st.rerun()

    st.markdown("#### Intended Use")

    st.markdown("**Dataset Use(s)**")

    if "uses_options" not in state:
        state.uses_options = [
            "Safe for production use",
            "Safe for research use",
            "Conditional use - some unsafe applications",
            "Only approved use"
        ]

    current_value = state.card_json["motivations_intentions"]["intended_use"]["dataset_uses"]

    state.card_json["motivations_intentions"]["intended_use"]["dataset_uses"] = st.selectbox(
        "Select **one**:",
        options=state.uses_options,
        index=state.uses_options.index(current_value)
                if current_value in state.uses_options \
                else 0,
        key="dataset_uses_input"
    )

    custom = st.text_input(
        "Add custom dataset use",
        placeholder="Type and press Enter",
        key="custom_dataset_use_input"
    )

    if custom and custom not in state.uses_options:
        log.info("[Data Card Editor] Adding custom dataset use: %s", custom)
        state.uses_options.append(custom)
        st.rerun()

    st.markdown("**Suitable Use Case(s)**")

    with st.container(border=True):
        st.markdown("Summarize known suitable and intended use cases of this dataset.")

        suitable_uses = (
            state.card_json["motivations_intentions"]["intended_use"]["suitable_use_cases"]["cases"]
        )

        for i, use in enumerate(suitable_uses):
            st.text_input(
                f"Suitable Use Case {i+1}",
                value=use["name"],
                key=f"suitable_use_{i}"
            )
            st.text_input(
                f"Summary for Use Case {i+1}",
                value=use["summary"],
                key=f"suitable_use_summary_{i}"
            )
            if len(suitable_uses) > 0:
                if st.button("Remove", key=f"suitable_use_remove_{i}"):
                    log.info("[Data Card Editor] Removing suitable use case: %s", use)
                    suitable_uses.pop(i)
                    st.rerun()

        if st.button("+ Add suitable use case", key="suitable_use_add"):
            suitable_uses.append({"name": "", "summary": ""})
            st.rerun()

        show_notes(
            state.card_json["motivations_intentions"]["intended_use"]["suitable_use_cases"],
            ("Use additional notes to capture any specific patterns that readers should"
             "look out for, or other relevant information or considerations."),
            "suitable_use_cases_notes_input"
        )

    st.markdown("**Unsuitable Use Case(s)**")

    with st.container(border=True):
        st.markdown("Summarize known unsuitable and unintended use cases of this dataset.")

        suitable_uses = (
            state.card_json["motivations_intentions"]["intended_use"]["unsuitable_use_cases"]["cases"]
        )

        for i, use in enumerate(suitable_uses):
            st.text_input(
                f"Unsuitable Use Case {i+1}",
                value=use["name"],
                key=f"unsuitable_use_{i}"
            )
            st.text_input(
                f"Summary for Use Case {i+1}",
                value=use["summary"],
                key=f"unsuitable_use_summary_{i}"
            )
            if len(suitable_uses) > 0:
                if st.button("Remove", key=f"unsuitable_use_remove_{i}"):
                    log.info("[Data Card Editor] Removing unsuitable use case: %s", use)
                    suitable_uses.pop(i)
                    st.rerun()

        if st.button("+ Add unsuitable use case", key="unsuitable_use_add"):
            suitable_uses.append({"name": "", "summary": ""})
            st.rerun()

        show_notes(
            state.card_json["motivations_intentions"]["intended_use"]["unsuitable_use_cases"],
            ("Use additional notes to capture any specific patterns that readers should"
             "look out for, or other relevant information or considerations."),
            "unsuitable_use_cases_notes_input"
        )
    
    st.markdown("**Research and Problem Space(s)**")

    state.card_json["motivations_intentions"]["intended_use"]["research_and_problem_spaces"] = st.text_area(
        "Provide a description of the specific problem space that this dataset intends to address.",
        value=state.card_json["motivations_intentions"]["intended_use"]["research_and_problem_spaces"],
        key="research_and_problem_spaces_input"
    )

    st.markdown("**Citation Guidelines**")

    state.card_json["motivations_intentions"]["intended_use"]["citation_guidelines"]["description"] = st.text_area(
        "Provide guidelines and steps for citing this dataset in research and/or production.",
        value=state.card_json["motivations_intentions"]["intended_use"]["citation_guidelines"]["description"],
        key="citation_guidelines_input"
    )

    show_notes(
        state.card_json["motivations_intentions"]["intended_use"]["citation_guidelines"],
        ("Use additional notes to capture any specific patterns that readers should look"
         "out for, or other relevant information or considerations."),
        "citation_guidelines_notes_input"
    )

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

            if len(terms) > 1:
                if st.button("Remove", key=f"term_remove_{i}"):
                    log.info("[Data Card Editor] Removing term of art: %s", term)
                    terms.pop(i)
                    st.rerun()

    if st.button("+ Add term of art", key="term_add"):
        log.info("[Data Card Editor] Adding a term of art")
        terms.append({"term": "", "definition": "", "source": "", "interpretation": ""})
        st.rerun()

def show_reflections_on_data_tab():
    st.markdown("### Reflections on Data")

    st.markdown("Use this space to include any additional information about the "
                "dataset that has not been captured by the Data Card.")

    reflections = state.card_json["reflections_on_data"]

    for i, reflection in enumerate(reflections):
        with st.container(border=True):
            st.caption(f"Reflection {i + 1}")
            col1, col2 = st.columns(2)
            with col1:
                reflection["title"] = st.text_area(
                    "Title",
                    value=reflection["title"],
                    key=f"title_{i}"
                )
            with col2:
                reflection["notes"] = st.text_area(
                    "Notes",
                    value=reflection["notes"],
                    key=f"notes_{i}"
                )

            if len(reflections) > 1:
                if st.button("Remove", key=f"reflection_remove_{i}"):
                    log.info("[Data Card Editor] Removing reflection: %s", reflection)
                    reflections.pop(i)
                    st.rerun()

    if st.button("+ Add reflection", key="reflection_add"):
        log.info("[Data Card Editor] Adding a reflection")
        reflections.append({"title": "", "notes": ""})
        st.rerun()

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
