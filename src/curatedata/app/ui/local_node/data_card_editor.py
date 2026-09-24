"""
Module for the Data Card Editor UI in the Streamlit app.
"""
import streamlit as st
import logging
import pandas as pd

from components.caption_notes import show_caption, show_notes
from helpers import make_dictionary_for_custom_transformation
from src.curatedata.app.core.local_node.data_card_editor import card_filler_agent_dialog

log = logging.getLogger("streamlit_app")

### HELPERS ###

def _render_annotation_task(entry, key_prefix):
    """Shared layout for annotation tasks and annotator tasks."""
    entry["task_type"] = st.text_input(
        "Task Type",
        value=entry["task_type"],
        key=f"{key_prefix}_task_type"
    )
    entry["description"] = st.text_area(
        "Task description",
        value=entry["description"],
        key=f"{key_prefix}_desc"
    )
    entry["instructions"] = st.text_area(
        "Task instructions",
        value=entry["instructions"],
        key=f"{key_prefix}_instr"
    )
    entry["methods"] = st.text_area(
        "Methods used",
        value=entry["methods"],
        key=f"{key_prefix}_methods"
    )
    entry["adjudication_policy"] = st.text_area(
        "Inter-rater adjudication policy",
        value=entry["adjudication_policy"],
        key=f"{key_prefix}_adj"
    )
    entry["golden_questions"] = st.text_area(
        "Golden questions",
        value=entry["golden_questions"],
        key=f"{key_prefix}_golden"
    )
    entry["notes"] = st.text_area(
        "Additional notes",
        value=entry["notes"],
        key=f"{key_prefix}_notes"
    )

def _show_distribution_section(label, key_prefix, data):
    """
    Data structure expected:
    {
        "validation_type": "",
        "items": [{"name": "", "percentage": 0.0}],
        "caption": "",
        "notes": ""
    }
    """
    data["validation_type"] = st.text_input(
        "Validation Type",
        value=data["validation_type"],
        key=f"{key_prefix}_validation_type"
    )

    st.markdown(f"**{label} Distribution**")

    for i, item in enumerate(data["items"]):
        col1, col2, col3 = st.columns([0.5, 0.3, 0.2])
        with col1:
            item["name"] = st.text_input(
                label,
                value=item["name"],
                key=f"{key_prefix}_item_name_{i}"
            )
        with col2:
            item["percentage"] = st.number_input(
                "Percentage (%)",
                min_value=0.0,
                max_value=100.0,
                value=item["percentage"],
                key=f"{key_prefix}_item_pct_{i}"
            )
        with col3:
            st.write("")
            st.write("")
            if st.button("Remove", key=f"{key_prefix}_remove_{i}"):
                data["items"].pop(i)
                st.rerun()

    if st.button(f"+ Add {label}", key=f"{key_prefix}_add"):
        data["items"].append({"name": "", "percentage": 0.0})
        st.rerun()

    show_caption(
        data,
        f"Caption for the {label} distribution table (optional)",
        f"{key_prefix}_caption_input"
    )
    show_notes(
        data,
        ("Use additional notes to capture any other relevant "
        f"information or considerations about the {label} distribution."),
        f"{key_prefix}_notes_input"
    )

def _show_distribution_validation_section(label, key_prefix, data):
    with st.expander(f"{label}", expanded=True):
        with st.container(border=True):
            for i, item in enumerate(data):
                item["validation_type"] = st.text_input(
                    "Validation Type",
                    value=item["validation_type"],
                    key=f"{key_prefix}_validation_type_{i}"
                )

                st.markdown(f"**{label} Distribution**")

                for j, sub_item in enumerate(item["items"]):
                    col1, col2, col3 = st.columns([0.5, 0.3, 0.2])
                    with col1:
                        sub_item["name"] = st.text_input(
                            label,
                            value=sub_item["name"],
                            key=f"{key_prefix}_item_name_{j}_{i}"
                        )
                    with col2:
                        sub_item["percentage"] = st.number_input(
                            "Percentage (%)",
                            min_value=0.0,
                            max_value=100.0,
                            value=sub_item["percentage"],
                            key=f"{key_prefix}_item_pct_{j}_{i}"
                        )
                    with col3:
                        st.write("")
                        st.write("")
                        if st.button("Remove", key=f"{key_prefix}_remove_{j}_{i}"):
                            item["items"].pop(j)
                            st.rerun()

                if st.button(f"+ Add {label}", key=f"{key_prefix}_add_{i}"):
                    item["items"].append({"name": "", "percentage": 0.0})
                    st.rerun()

                show_caption(
                    item,
                    f"Caption for the {label} distribution table (optional)",
                    f"{key_prefix}_caption_input_{i}"
                )
                show_notes(
                    item,
                    ("Use additional notes to capture any other relevant "
                    f"information or considerations about the {label} distribution."),
                    f"{key_prefix}_notes_input_{i}"
                )
                if st.button("Remove this Validation Type", key=f"{key_prefix}_remove_type_{i}"):
                    data.pop(i)
                    st.rerun()
            if st.button(f"+ Add {label} Validation Type", key=f"{key_prefix}_add_type"):
                data.append({
                    "validation_type": "",
                    "items": [],
                    "caption": "",
                    "notes": ""
                })
                st.rerun()

def _show_collection_section(state, collection):
    st.markdown("#### Collection")

    # --- Method(s) Used ---
    with st.expander("Method(s) Used", expanded=True):
        if "collection_methods_options" not in state:
            state["collection_methods_options"] = [
                "API", "Artificially Generated", "Crowdsourced - Paid",
                "Crowdsourced - Volunteer", "Vendor Collection Efforts",
                "Scraped or Crawled", "Survey, forms, or polls",
                "Taken from other existing datasets", "Unknown",
                "To be determined"
            ]
        for m in collection["methods_used"]:
            if m not in state["collection_methods_options"]:
                state["collection_methods_options"].append(m)
        collection["methods_used"] = st.multiselect(
            "Select **all applicable** methods used to collect data:",
            options=state["collection_methods_options"],
            default=collection["methods_used"],
            key="data_editor_prov_methods_used"
        )
        custom = st.text_input(
            "Add custom method not listed above (optional)",
            key="data_editor_prov_methods_used_custom"
        )
        if custom and custom not in state["collection_methods_options"]:
            state["collection_methods_options"].append(custom)
            st.session_state["prov_methods_used_custom"] = ""
            st.rerun()

    # --- Methodology Details ---
    with st.expander("Methodology Detail(s)", expanded=True):
        st.markdown("Provide a description of each collection method used.")
        for i, method in enumerate(collection["methodologies"]):
            st.markdown(f"**Collection Method {i + 1}**")
            with st.container(border=True):
                method["collection_type"] = st.text_input(
                    "Collection Type", value=method["collection_type"],
                    key=f"prov_method_type_{i}"
                )
                method["source"] = st.text_area(
                    "Source (include links where available)", value=method["source"],
                    key=f"prov_method_source_{i}"
                )
                method["platform"] = st.text_area(
                    "Platform name, description & links)", value=method["platform"],
                    key=f"prov_method_platform_{i}"
                )
                method["is_sensitive"] = st.radio(
                    "Is this source considered sensitive or high-risk?",
                    options=["Yes", "No"],
                    index=["Yes", "No"].index(method["is_sensitive"]),
                    horizontal=True,
                    key=f"prov_method_sensitive_{i}"
                )
                method["dates_of_collection"] = st.text_input(
                    "Dates of Collection (MMM YYYY – MMM YYYY)",
                    value=method["dates_of_collection"],
                    key=f"prov_method_dates_{i}"
                )

                if "primary_modalities" not in state:
                    state["primary_modalities"] = [
                        "Image Data", "Text Data", "Tabular Data", "Audio Data",
                        "Video Data", "Time Series", "Graph Data", "Geospatial Data",
                        "Unknown", "Multimodal (please specify)", "Others (please specify)"
                    ]

                modality = st.selectbox(
                    "Primary Modality of Collection Data",
                    options=state["primary_modalities"],
                    index=state["primary_modalities"].index(method["primary_modality"])
                        if method["primary_modality"] in state["primary_modalities"]
                        else 2,
                    key=f"prov_method_modality_{i}"
                )
                method["primary_modality"] = modality
                if modality in ("Multimodal (please specify)", "Others (please specify)"):
                    method["primary_modality_other"] = st.text_input(
                        "Please specify", value=method["primary_modality_other"],
                        key=f"prov_method_modality_other_{i}"
                    )

                if "update_frequencies" not in state:
                    state["update_frequencies"] = [
                        "Yearly", "Quarterly", "Monthly", "Biweekly", "Weekly",
                        "Daily", "Hourly", "Static", "Others (please specify)"
                    ]

                freq = st.selectbox(
                    "Update Frequency for Collected Data",
                    options=state["update_frequencies"],
                    index=state["update_frequencies"].index(method["update_frequency"]) if \
                          method["update_frequency"] in state["update_frequencies"] else 0,
                    key=f"prov_method_freq_{i}"
                )
                method["update_frequency"] = freq
                if freq == "Others (please specify)":
                    method["update_frequency_other"] = st.text_input(
                        "Please specify", value=method["update_frequency_other"],
                        key=f"prov_method_freq_other_{i}"
                    )

                st.markdown("**Additional Links**")
                method["links"]["access_policy"] = st.text_input(
                    "Access Policy URL", value=method["links"]["access_policy"],
                    key=f"prov_method_link_access_{i}"
                )
                method["links"]["wipeout_policy"] = st.text_input(
                    "Wipeout Policy URL", value=method["links"]["wipeout_policy"],
                    key=f"prov_method_link_wipeout_{i}"
                )
                method["links"]["retention_policy"] = st.text_input(
                    "Retention Policy URL", value=method["links"]["retention_policy"],
                    key=f"prov_method_link_retention_{i}"
                )

                show_notes(
                    method,
                    ("Use additional notes to capture any other relevant information or "
                     "considerations about this collection method."),
                    f"prov_method_notes_{i}"
                )

                if st.button("Remove this Method", key=f"prov_method_remove_{i}"):
                    collection["methodologies"].pop(i)
                    st.rerun()

        if st.button("+ Add Collection Method", key="data_editor_prov_method_add"):
            collection["methodologies"].append(
                {
                    "collection_type": "",
                    "source": "",
                    "platform": "",
                    "is_sensitive": "No",
                    "dates_of_collection": "",
                    "primary_modality": "",
                    "primary_modality_other": "",
                    "update_frequency": "",
                    "update_frequency_other": "",
                    "links": {
                        "access_policy": "",
                        "wipeout_policy": "",
                        "retention_policy": ""
                    },
                    "notes": ""
                }
            )
            st.rerun()

    # --- Source Descriptions ---
    with st.expander("Source Description(s)", expanded=True):
        st.markdown("Provide a description of each upstream source of data.")
        for i, src in enumerate(collection["source_descriptions"]):
            st.markdown(f"**Source {i + 1}**")
            with st.container(border=True):
                src["name"] = st.text_input(
                    "Source name or identifier", value=src["name"],
                    key=f"prov_src_name_{i}"
                )
                src["source"] = st.text_area(
                    "Source description (include links, examples, metrics, visualizations)",
                    value=src["source"], key=f"prov_src_desc_{i}"
                )
                if src["notes"] != "":
                        show_notes(
                            src,
                            "Additional Notes",
                            f"prov_src_notes_{i}"
                        )
                if st.button("Remove", key=f"prov_src_remove_{i}"):
                    collection["source_descriptions"].pop(i)
                    st.rerun()

        if st.button("+ Add Source", key="data_editor_prov_src_add"):
            collection["source_descriptions"].append({"name": "","source": "", "notes": ""})
            st.rerun()

    # --- Collection Cadence ---
    with st.expander("Collection Cadence", expanded=True):
        if "cadence_options" not in state:
            state["cadence_options"] = [
                "**Static:** Data was collected once from single or multiple sources.",
                "**Streamed:** Data is continuously acquired from single or multiple sources.",
                "**Dynamic:** Data is updated regularly from single or multiple sources.",
                "**Others:** Please specify"
            ]

        for v in collection["cadence"]:
            if v not in state["cadence_options"]:
                state["cadence_options"].append(v)

        collection["cadence"] = st.multiselect(
            "Select **all applicable**",
            options=state["cadence_options"] ,
            default=collection["cadence"],
            key="data_editor_prov_cadence"
        )
        if "Others (please specify)" in collection["cadence"]:
            collection["cadence_other"] = st.text_input(
                "Please specify other cadence",
                value=collection.get("cadence_other", ""),
                key="data_editor_prov_cadence_other"
            )

    # --- Data Integration ---
    with st.expander("Data Integration", expanded=True):
        st.markdown("List all fields collected from different sources, and specify if "
                    "they were included or excluded from the dataset.")
        for i, integ in enumerate(collection["data_integrations"]):
            st.markdown(f"**Source {i + 1}**")
            with st.container(border=True):
                integ["source"] = st.text_input(
                    "Source", value=integ["source"],
                    key=f"prov_integ_source_{i}"
                )

                st.markdown("**Included Fields**")
                for j, field in enumerate(integ["included_fields"]):
                    col1, col2, col3 = st.columns([0.3, 0.6, 0.1])
                    with col1:
                        field["name"] = st.text_input(
                            "Field Name", value=field["name"],
                            key=f"prov_integ_inc_name_{i}_{j}"
                        )
                    with col2:
                        field["description"] = st.text_input(
                            "Description", value=field["description"],
                            key=f"prov_integ_inc_desc_{i}_{j}"
                        )
                    with col3:
                        st.write("")
                        st.write("")
                        if st.button("Remove", key=f"prov_integ_inc_remove_{i}_{j}"):
                            integ["included_fields"].pop(j)
                            st.rerun()
                if st.button("+ Add Included Field", key=f"prov_integ_inc_add_{i}"):
                    integ["included_fields"].append({"name": "", "description": ""})
                    st.rerun()
                integ["included_notes"] = st.text_area(
                    "Additional Notes (Included)",
                    value=integ["included_notes"],
                    key=f"prov_integ_inc_notes_{i}"
                )

                st.markdown("**Excluded Fields**")
                for j, field in enumerate(integ["excluded_fields"]):
                    col1, col2, col3 = st.columns([0.3, 0.6, 0.1])
                    with col1:
                        field["name"] = st.text_input(
                            "Field Name", value=field["name"],
                            key=f"prov_integ_exc_name_{i}_{j}"
                        )
                    with col2:
                        field["description"] = st.text_input(
                            "Description", value=field["description"],
                            key=f"prov_integ_exc_desc_{i}_{j}"
                        )
                    with col3:
                        st.write("")
                        st.write("")
                        if st.button("Remove", key=f"prov_integ_exc_remove_{i}_{j}"):
                            integ["excluded_fields"].pop(j)
                            st.rerun()
                if st.button("+ Add Excluded Field", key=f"prov_integ_exc_add_{i}"):
                    integ["excluded_fields"].append({"name": "", "description": ""})
                    st.rerun()
                integ["excluded_notes"] = st.text_area(
                    "Additional Notes (Excluded)", value=integ["excluded_notes"],
                    key=f"prov_integ_exc_notes_{i}"
                )

                if st.button("Remove this Source", key=f"prov_integ_remove_{i}"):
                    collection["data_integrations"].pop(i)
                    st.rerun()

        if st.button("+ Add Source", key="data_editor_prov_integ_add"):
            collection["data_integrations"].append(
                {
                    "source": "",
                    "included_fields": [{"name": "", "description": ""}],
                    "included_notes": "",
                    "excluded_fields": [{"name": "", "description": ""}],
                    "excluded_notes": ""
                }
            )
            st.rerun()

    # --- Data Processing ---
    with st.expander("Data Processing", expanded=True):
        st.markdown("Summarize how data from different sources or methods aggregated, "
                    "processed, or connected.")
        for i, proc in enumerate(collection["data_processings"]):
            st.markdown(f"**Processing Entry {i + 1}**")
            with st.container(border=True):
                proc["collection_method_or_source"] = st.text_input(
                    "Collection Method or Source", value=proc["collection_method_or_source"],
                    key=f"prov_proc_method_{i}"
                )
                proc["description"] = st.text_area(
                    "Description (include links)", value=proc["description"],
                    key=f"prov_proc_desc_{i}"
                )
                proc["methods"] = st.text_area(
                    "Methods Employed (include links)", value=proc["methods"],
                    key=f"prov_proc_methods_{i}"
                )
                proc["tools"] = st.text_area(
                    "Tools or Libraries (include links)", value=proc["tools"],
                    key=f"prov_proc_tools_{i}"
                )
                show_notes(
                    proc,
                    ("Use additional notes to capture any other relevant information or "
                     "considerations about this data processing step."),
                    f"prov_proc_notes_{i}"
                )
                if st.button("Remove", key=f"prov_proc_remove_{i}"):
                    collection["data_processings"].pop(i)
                    st.rerun()

        if st.button("+ Add Processing Entry", key="data_editor_prov_proc_add"):
            collection["data_processings"].append(
                {
                    "collection_method_or_source": "",
                    "description": "",
                    "methods": "",
                    "tools": "",
                    "notes": ""
                }
            )
            st.rerun()

def _show_criteria_subsection(label, key_prefix, items, notes_key, data):
    st.markdown(f"**{label}**")
    for i, item in enumerate(items):
        with st.container(border=True):
            item["method_or_source"] = st.text_input(
                "Collection Method or Source", value=item["method_or_source"],
                key=f"{key_prefix}_method_{i}"
            )
            item["summary"] = st.text_area(
                f"{label} Summary (include links)", value=item["summary"],
                key=f"{key_prefix}_summary_{i}"
            )
            if st.button("Remove", key=f"{key_prefix}_remove_{i}"):
                items.pop(i)
                st.rerun()

    if st.button(f"+ Add {label} Entry", key=f"{key_prefix}_add"):
        items.append({"method_or_source": "", "summary": ""})
        st.rerun()

    data[notes_key] = st.text_area(
        "Use additional notes to capture any other relevant information or considerations.",
        value=data[notes_key],
        key=f"{key_prefix}_notes"
    )

def _show_collection_criteria_section(criteria):
    st.markdown("#### Collection Criteria")

    with st.expander("Data Selection", expanded=True):
        st.markdown("Summarize the data selection criteria.")
        _show_criteria_subsection(
            "Data Selection", "prov_sel",
            criteria["data_selection"], "data_selection_notes", criteria
        )

    with st.expander("Data Inclusion", expanded=True):
        st.markdown("Summarize the data inclusion criteria.")
        _show_criteria_subsection(
            "Data Inclusion", "prov_inc",
            criteria["data_inclusion"], "data_inclusion_notes", criteria
        )

    with st.expander("Data Exclusion", expanded=True):
        st.markdown("Summarize the data exclusion criteria.")
        _show_criteria_subsection(
            "Data Exclusion", "prov_exc",
            criteria["data_exclusion"], "data_exclusion_notes", criteria
        )

def _show_relationship_subsection(label, key_prefix, items, notes_key, data):
    for i, item in enumerate(items):
        with st.container(border=True):
            item["source_type"] = st.text_input(
                "Source Type", value=item["source_type"],
                key=f"{key_prefix}_type_{i}"
            )
            item["summary"] = st.text_area(
                "Summary (include links)", value=item["summary"],
                key=f"{key_prefix}_summary_{i}"
            )
            if st.button("Remove", key=f"{key_prefix}_remove_{i}"):
                items.pop(i)
                st.rerun()

    if st.button(f"+ Add {label} Entry", key=f"{key_prefix}_add"):
        items.append({"source_type": "", "summary": ""})
        st.rerun()

    if notes_key:
        data[notes_key] = st.text_area(
            "Use additional notes to capture any other relevant information or considerations.",
            value=data[notes_key],
            key=f"{key_prefix}_notes"
        )

def _show_relationship_to_source_section(rel):
    st.subheader("Relationship to Source")

    with st.expander("Use & Utility(ies)", expanded=True):
        st.markdown("Describe how the resulting dataset is aligned with the purposes, "
                    "motivations, or intended use of the upstream source(s).")
        _show_relationship_subsection(
            "Use & Utility", "prov_use",
            rel["use_utilities"], "use_notes", rel
        )

    with st.expander("Benefit and Value(s)", expanded=True):
        st.markdown("Summarize the benefits of the resulting dataset to its consumers,"
                    "compared to the upstream source(s).")
        _show_relationship_subsection(
            "Benefit", "prov_ben",
            rel["benefits"], "benefits_notes", rel
        )

    with st.expander("Limitation(s) and Trade-Off(s)", expanded=True):
        st.markdown("What are the limitations of the resulting dataset to its consumers, "
                    "compared to the upstream source(s)? Break down by source type.")
        _show_relationship_subsection(
            "Limitation", "prov_lim",
            rel["limitations"], None, rel
        )

def _show_version_maintenance_section(state, vm):
    st.subheader("Version and Maintenance")
    st.info("Fill this next row if this is not the first version of the dataset, "
            "and there is no data card available for the first version")

    with st.expander("First Version", expanded=True):
        if "status_options" not in state:
            state["status_options"] = ["Actively Maintained", "Limited Maintenance", "Deprecated"]

        st.markdown("Provide a **basic description of the first version** of this dataset.")
        fv = vm["first_version"]
        col1, col2 = st.columns(2)
        with col1:
            fv["release_date"] = st.text_input(
                "Release Date (MM/YYYY)", value=fv["release_date"],
                key="data_editor_prov_vm_release_date"
            )
            fv["size"] = st.text_input(
                "Size of Dataset", value=fv["size"],
                key="data_editor_prov_vm_size"
            )
        with col2:
            fv["link"] = st.text_input(
                "Link to Dataset", value=fv["link"],
                key="data_editor_prov_vm_link"
            )
            fv["num_instances"] = st.text_input(
                "Number of Instances", value=fv["num_instances"],
                key="data_editor_prov_vm_instances"
            )
        fv["status"] = st.selectbox(
            "Status",
            options=state["status_options"],
            index=state["status_options"].index(fv["status"]),
            key="data_editor_prov_vm_status"
        )

    with st.expander("Note(s) and Caveat(s)", expanded=True):
        st.markdown("Summarize the caveats or nuances of the first version of this "
                    "dataset that may affect the use of the current version.")
        vm["notes_and_caveats"]["text"] = st.text_area(
            ("Summarize the caveats or nuances of the first version of this"
             "dataset that may affect the use of the current version."),
            value=vm["notes_and_caveats"]["text"],
            key="data_editor_prov_vm_notes_caveats"
        )
        show_notes(
            vm["notes_and_caveats"],
            ("Use additional notes to capture any other relevant information or"
             "considerations about the caveats and nuances of the first version."),
            "prov_vm_notes_caveats_add"
        )

    with st.expander("Cadence", expanded=True):
        if "cadence_options_vm" not in state:
            state["cadence_options_vm"] = [
                "Yearly", "Quarterly", "Monthly", "Biweekly",
                "Weekly", "Daily", "Hourly", "Static", "Others (please specify)"
            ]
        cadence = st.selectbox(
            "Select **one**:",
            options=state["cadence_options_vm"],
            index=state["cadence_options_vm"].index(vm["cadence"])
                  if vm["cadence"] in state["cadence_options_vm"] else 0,
            key="data_editor_prov_vm_cadence"
        )
        vm["cadence"] = cadence
        if cadence == "Others (please specify)":
            vm["cadence_other"] = st.text_input(
                "Please specify", value=vm.get("cadence_other", ""),
                key="data_editor_prov_vm_cadence_other"
            )

    with st.expander("Last and Next Update(s)", expanded=True):
        st.markdown("Please describe the update schedule")
        col1, col2 = st.columns(2)
        with col1:
            vm["last_update"] = st.text_input(
                "Date of Last Update (DD/MM/YYYY)", value=vm["last_update"],
                key="data_editor_prov_vm_last_update"
            )
            vm["total_affected"] = st.text_input(
                "Total Data Points Affected", value=vm["total_affected"],
                key="data_editor_prov_vm_total_affected"
            )
            vm["points_updated"] = st.text_input(
                "Data Points Updated", value=vm["points_updated"],
                key="data_editor_prov_vm_points_updated"
            )
        with col2:
            vm["next_update"] = st.text_input(
                "Date of Next Update (DD/MM/YYYY)", value=vm["next_update"],
                key="data_editor_prov_vm_next_update"
            )
            vm["points_added"] = st.text_input(
                "Data Points Added", value=vm["points_added"],
                key="data_editor_prov_vm_points_added"
            )
            vm["points_removed"] = st.text_input(
                "Data Points Removed", value=vm["points_removed"],
                key="data_editor_prov_vm_points_removed"
            )

    with st.expander("Changes on Update(s)", expanded=True):
        st.markdown("Summarize the changes that occur when the dataset is refreshed.")
        for i, change in enumerate(vm["changes_on_update"]):
            with st.container(border=True):
                change["source_type"] = st.text_input(
                    "Source Type", value=change["source_type"],
                    key=f"prov_vm_change_type_{i}"
                )
                change["summary"] = st.text_area(
                    "Summary (include links)", value=change["summary"],
                    key=f"prov_vm_change_summary_{i}"
                )
                if st.button("Remove", key=f"prov_vm_change_remove_{i}"):
                    vm["changes_on_update"].pop(i)
                    st.rerun()

        if st.button("+ Add Change Entry", key="data_editor_prov_vm_change_add"):
            vm["changes_on_update"].append({"source_type": "", "summary": ""})
            st.rerun()

        vm["changes_notes"] = st.text_area(
            ("Use additional notes to capture any other relevant information or"
             "considerations."), value=vm["changes_notes"],
            key="data_editor_prov_vm_changes_notes"
        )

def _show_intentionality_section(label, key_prefix, items, notes_key, data):
    st.markdown(f"**{label}**")
    for i, item in enumerate(items):
        with st.container(border=True):
            col1, col2, col3 = st.columns([0.3, 0.6, 0.1])
            with col1:
                item["field_name"] = st.text_input(
                    "Field Name", value=item["field_name"],
                    key=f"{key_prefix}_field_name_{i}"
                )
            with col2:
                item["description"] = st.text_input(
                    "Description", value=item["description"],
                    key=f"{key_prefix}_field_desc_{i}"
                )
            with col3:
                if st.button("Remove", key=f"{key_prefix}_remove_{i}"):
                    items.pop(i)
                    st.rerun()
    if st.button(f"+ Add {label} Field", key=f"{key_prefix}_add"):
        items.append({"field_name": "", "description": ""})
        st.rerun()
    data[notes_key] = st.text_area(
        "Use additional notes to capture any other relevant information or considerations.",
        value=data[notes_key],
        key=f"{key_prefix}_notes"
    )

def _show_distributions_section_human(data):
    for i, dist in enumerate(data["distributions"]):
        st.markdown(f"**Human Attribute {i + 1}**")
        with st.container(border=True):

            dist["human_attribute"] = st.text_input(
                "Human Attribute (e.g. Gender, Age, Location)",
                value=dist["human_attribute"],
                key=f"dist_attr_{i}"
            )

            # --- Manage columns (labels/classes) ---
            st.markdown("**Labels / Classes (columns)**")
            for j, label in enumerate(dist["labels"]):
                col1, col2 = st.columns([0.8, 0.2])
                with col1:
                    dist["labels"][j] = st.text_input(
                        f"Label {j + 1}", value=label,
                        key=f"dist_label_{i}_{j}"
                    )
                with col2:
                    st.write("")
                    st.write("")
                    if st.button("Remove", key=f"dist_label_remove_{i}_{j}"):
                        dist["labels"].pop(j)
                        for stat in dist["statistics"]:
                            stat["values"].pop(j)
                        st.rerun()

            if st.button("+ Add Label/Class", key=f"dist_label_add_{i}"):
                dist["labels"].append("")
                for stat in dist["statistics"]:
                    stat["values"].append("")
                st.rerun()

            st.divider()

            # --- Statistic rows ---
            st.markdown("**Statistics (rows)**")

            num_labels = len(dist["labels"])

            for k, stat in enumerate(dist["statistics"]):
                # Ensure values list stays in sync with labels
                while len(stat["values"]) < num_labels:
                    stat["values"].append("")
                while len(stat["values"]) > num_labels:
                    stat["values"].pop()

                cols = st.columns([0.25] + [0.75 / max(num_labels, 1)] * num_labels)
                with cols[0]:
                    stat["name"] = st.text_input(
                        "Statistic", value=stat["name"],
                        key=f"dist_stat_name_{i}_{k}"
                    )
                for j in range(num_labels):
                    with cols[j + 1]:
                        stat["values"][j] = st.text_input(
                            dist["labels"][j] or f"Label {j + 1}",
                            value=stat["values"][j],
                            key=f"dist_stat_val_{i}_{k}_{j}"
                        )

                if st.button("Remove row", key=f"dist_stat_remove_{i}_{k}"):
                    dist["statistics"].pop(k)
                    st.rerun()

            if st.button("+ Add Statistic Row", key=f"dist_stat_add_{i}"):
                dist["statistics"].append({
                    "name": "",
                    "values": [""] * num_labels
                })
                st.rerun()

            st.divider()

            dist["caption"] = st.text_input(
                "Caption", value=dist["caption"],
                placeholder="Provide a caption for the above table or visualization.",
                key=f"dist_caption_{i}"
            )
            dist["notes"] = st.text_area(
                "Additional Notes", value=dist["notes"],
                key=f"dist_notes_{i}"
            )

            if st.button("Remove this Attribute Distribution", key=f"dist_remove_{i}"):
                data["distributions"].pop(i)
                st.rerun()

    if st.button("+ Add Human Attribute Distribution", key="data_editor_dist_add"):
        data["distributions"].append(
            {
                "human_attribute": "",
                "labels": [""],
                "statistics": [
                    {"name": "Count", "values": [""]}
                ],
                "caption": "",
                "notes": ""
            }
        )
        st.rerun()

def _show_use_with_other_data(state, data):
    st.markdown("#### Use with Other Data")

    with st.expander("Safety Level", expanded=True):
        if "safety_level_options" not in state:
            state["safety_level_options"] = [
                "Safe to use with other data",
                "Conditionally safe to use with other data",
                "Should not be used with other data",
                "Unknown"
            ]
        if data["safety_level"] not in state["safety_level_options"]:
            state["safety_level_options"].append(data["safety_level"])
        data["safety_level"] = st.selectbox(
            "Select **one**",
            options=state["safety_level_options"],
            index=state["safety_level_options"].index(
                data["safety_level"]
            ) if data["safety_level"] in state["safety_level_options"] else 0,
            key="data_editor_use_other_safety_level"
        )
        custom = st.text_input(
            "Add custom safety level (optional)",
            key="data_editor_use_other_safety_level_custom"
        )
        if custom and custom not in state["safety_level_options"]:
            state["safety_level_options"].append(custom)
            st.session_state["use_other_safety_level_custom"] = ""
            st.rerun()

    with st.expander("Known Safe Dataset(s) or Data Type(s)", expanded=True):
        st.markdown("List the known datasets or data types and corresponding "
                    "transformations that **are safe to join or aggregate** this dataset with.")

        for i, entry in enumerate(data["known_safe_datasets_or_types"]):
            with st.container(border=True):
                col1, col2, col3 = st.columns([0.2, 0.7, 0.1])
                with col1:
                    entry["dataset_or_type"] = st.text_input(
                        "Dataset or Data Type", value=entry["dataset_or_type"],
                        key=f"use_other_safe_dataset_{i}"
                    )
                with col2:
                    entry["summary"] = st.text_area(
                        "Summary", value=entry["summary"],
                        key=f"use_other_safe_summary_{i}"
                    )
                with col3:
                    st.write("")
                    st.write("")
                    if st.button("Remove", key=f"use_other_safe_remove_{i}"):
                        data["known_safe_datasets_or_types"].pop(i)
                        st.rerun()
        if st.button("+ Add Known Safe Dataset or Type", key="data_editor_use_other_safe_add"):
            data["known_safe_datasets_or_types"].append({"dataset_or_type": "", "summary": ""})
            st.rerun()

    with st.expander("Best Practices", expanded=True):
        st.markdown("Summarize best practices for using this dataset with other "
                    "datasets or data types.")

        data["best_practices"]["text"] = st.text_area(
            "Best Practices", value=data["best_practices"]["text"],
            key="data_editor_use_other_best_practices"
        )
        show_notes(
            data["best_practices"],
            ("Use additional notes to capture any other relevant information or "
             "considerations."),
            "use_other_best_practices_notes"
        )

    if data["safety_level"] in (
        "Conditionally safe to use with other data",
        "Should not be used with other data"
    ):
        with st.expander("Known Unsafe Dataset(s) or Data Type(s)", expanded=True):
            st.markdown("List the known datasets or data types and corresponding transformations "
                        "that are **unsafe to join or aggregate** with this dataset.")
            for i, entry in enumerate(data["known_unsafe_datasets_or_types"]):
                with st.container(border=True):
                    col1, col2, col3 = st.columns([0.2, 0.7, 0.1])
                    with col1:
                        entry["dataset_or_type"] = st.text_input(
                            "Dataset or Data Type", value=entry["dataset_or_type"],
                            key=f"use_other_unsafe_dataset_{i}"
                        )
                    with col2:
                        entry["summary"] = st.text_area(
                            "Summary", value=entry["summary"],
                            key=f"use_other_unsafe_summary_{i}"
                        )
                    with col3:
                        st.write("")
                        st.write("")
                        if st.button("Remove", key=f"use_other_unsafe_remove_{i}"):
                            data["known_unsafe_datasets_or_types"].pop(i)
                            st.rerun()
            if st.button(
                "+ Add Known Unsafe Dataset or Type",
                key="data_editor_use_other_unsafe_add"
            ):
                data["known_unsafe_datasets_or_types"].append(
                    {"dataset_or_type": "", "summary": ""}
                )
                st.rerun()

        with st.expander("Limitation(s) and Recommendation(s)", expanded=True):
            st.markdown("Summarize limitations of the dataset that introduce foreseeable risks "
                        "when the dataset is conjoined with other datasets.")

            data["limitations_and_recommendations"]["summary"] = st.text_area(
                "Summarize here. Include links and metrics where applicable.",
                value=data["limitations_and_recommendations"]["summary"],
                key="data_editor_use_other_limitation_summary"
            )

            for i, limitation in enumerate(data["limitations_and_recommendations"]["list"]):
                col1, col2, col3 = st.columns([0.2, 0.7, 0.1])
                with col1:
                    limitation["limitation"] = st.text_input(
                        "Limitation", value=limitation["limitation"],
                        key=f"use_other_limitation_{i}"
                    )
                with col2:
                    limitation["summary_recommendation"] = st.text_area(
                        "Dataset or data type, description and recommendation.",
                        value=limitation["summary_recommendation"],
                        key=f"use_other_recommendation_{i}"
                    )
                with col3:
                    st.write("")
                    st.write("")
                    if st.button("Remove", key=f"use_other_limitation_remove_{i}"):
                        data["limitations_and_recommendations"]["list"].pop(i)
                        st.rerun()
            if st.button(
                "+ Add Limitation and Recommendation",
                key="data_editor_use_other_limitation_add"
            ):
                data["limitations_and_recommendations"]["list"].append(
                    {"limitation": "", "summary_recommendation": ""}
                )
                st.rerun()

            show_notes(
                data["limitations_and_recommendations"],
                ("Use additional notes to capture any other relevant information or "
                 "considerations."),
                "use_other_limitation_notes"
            )

def _show_forking_and_sampling(state, data):
    st.markdown("#### Forking & Sampling")

    with st.expander("Safety Level", expanded=True):
        if "safety_level_forking_options" not in state:
            state["safety_level_forking_options"] = [
                "Safe to form and/or sample",
                "Conditionally safe to fork and/or sample",
                "Should not be forked and/or sampled",
                "Unknown"
            ]
        if data["safety_level"] not in state["safety_level_forking_options"]:
            state["safety_level_forking_options"].append(data["safety_level"])
        data["safety_level"] = st.selectbox(
            "Select **one**",
            options=state["safety_level_forking_options"],
            index=state["safety_level_forking_options"].index(
                data["safety_level"]
            ) if data["safety_level"] in state["safety_level_forking_options"] else 0,
            key="data_editor_use_other_safety_level_forking"
        )
        custom = st.text_input(
            "Add custom safety level (optional)",
            key="data_editor_use_other_safety_level_forking_custom"
        )
        if custom and custom not in state["safety_level_forking_options"]:
            state["safety_level_forking_options"].append(custom)
            st.session_state["use_other_safety_level_forking_custom"] = ""
            st.rerun()

    with st.expander("Acceptable Sampling Method(s)", expanded=True):
        if "acceptable_sampling_methods_options" not in state:
            state["acceptable_sampling_methods_options"] = [
                "Cluster Sampling",
                "Haphazard Sampling",
                "Multi-stage sampling",
                "Random Sampling",
                "Retrospective Sampling",
                "Stratified Sampling",
                "Systematic Sampling",
                "Weighted Sampling",
                "Unknown",
                "Unsampled"
            ]
        for v in data["acceptable_sampling_methods"]:
            if v not in state["acceptable_sampling_methods_options"]:
                state["acceptable_sampling_methods_options"].append(v)
        data["acceptable_sampling_methods"] = st.multiselect(
            "Select **all applicable** acceptable methods to sample this dataset",
            options=state["acceptable_sampling_methods_options"],
            default=data["acceptable_sampling_methods"],
            key="data_editor_use_other_acceptable_sampling_methods"
        )
        custom = st.text_input(
            "Add custom sampling method (optional)",
            key="data_editor_use_other_acceptable_sampling_methods_custom"
        )
        if custom and custom not in state["acceptable_sampling_methods_options"]:
            state["acceptable_sampling_methods_options"].append(custom)
            st.session_state["use_other_acceptable_sampling_methods_custom"] = ""
            st.rerun()

    with st.expander("Best Practices", expanded=True):
        st.markdown("Summarize the best practices for forking or sampling this dataset.")

        data["best_practices"]["text"] = st.text_area(
            "Best Practices", value=data["best_practices"]["text"],
            key="data_editor_use_other_forking_best_practices"
        )
        show_notes(
            data["best_practices"],
            ("Use additional notes to capture any other relevant information or "
             "considerations."),
            "use_other_forking_best_practices_notes"
        )

    if data["safety_level"] in (
        "Conditionally safe to fork and/or sample",
        "Should not be forked and/or sampled"
    ):
        with st.expander("Risk(s) and Mitigation(s)", expanded=True):
            st.markdown("Summarize known or residual risks associated with forking and "
                        "sampling methods when applied to the dataset.")
            data["risks_and_mitigations"]["summary"] = st.text_area(
                "Summarize here. Include links and metrics where applicable.",
                value=data["risks_and_mitigations"]["summary"],
                key="data_editor_use_other_forking_risks_summary"
            )

            for i, risk in enumerate(data["risks_and_mitigations"]["list"]):
                col1, col2, col3 = st.columns([0.2, 0.7, 0.1])
                with col1:
                    risk["risk"] = st.text_input(
                        "Risk", value=risk["risk"],
                        key=f"use_other_forking_risk_{i}"
                    )
                with col2:
                    risk["summary_mitigation"] = st.text_area(
                        "Summary of risk and mitigation.", value=risk["summary_mitigation"],
                        key=f"use_other_forking_mitigation_{i}"
                    )
                with col3:
                    st.write("")
                    st.write("")
                    if st.button("Remove", key=f"use_other_forking_risk_remove_{i}"):
                        data["risks_and_mitigations"]["list"].pop(i)
                        st.rerun()
            if st.button("+ Add Risk and Mitigation", key="data_editor_use_other_forking_risk_add"):
                data["risks_and_mitigations"]["list"].append({"risk": "", "summary_mitigation": ""})
                st.rerun()
            show_notes(
                data["risks_and_mitigations"],
                ("Use additional notes to capture any other relevant information or "
                 "considerations."),
                "use_other_forking_risks_notes"
            )

        with st.expander("Limitation(s) and Recommendation(s)", expanded=True):
            st.markdown("Summarize the limitations that the dataset introduces when forking "
                        "or sampling the dataset and corresponding recommendations.")

            data["limitations_and_recommendations"]["summary"] = st.text_area(
                "Summarize here. Include links and metrics where applicable.",
                value=data["limitations_and_recommendations"]["summary"],
                key="data_editor_use_other_forking_limitation_summary"
            )

            for i, limitation in enumerate(data["limitations_and_recommendations"]["list"]):
                col1, col2, col3 = st.columns([0.2, 0.7, 0.1])
                with col1:
                    limitation["limitation"] = st.text_input(
                        "Limitation", value=limitation["limitation"],
                        key=f"use_other_forking_limitation_{i}"
                    )
                with col2:
                    limitation["summary_recommendation"] = st.text_area(
                        "Dataset or data type, description and recommendation.",
                        value=limitation["summary_recommendation"],
                        key=f"use_other_forking_recommendation_{i}"
                    )
                with col3:
                    st.write("")
                    st.write("")
                    if st.button("Remove", key=f"use_other_forking_limitation_remove_{i}"):
                        data["limitations_and_recommendations"]["list"].pop(i)
                        st.rerun()
            if st.button(
                "+ Add Limitation and Recommendation",
                key="data_editor_use_other_forking_limitation_add"
            ):
                data["limitations_and_recommendations"]["list"].append(
                    {"limitation": "", "summary_recommendation": ""}
                )
                st.rerun()

            show_notes(
                data["limitations_and_recommendations"],
                ("Use additional notes to capture any other relevant information or "
                 "considerations."),
                "use_other_forking_limitation_notes"
            )

def _show_use_in_ml_or_ai_systems(state, data):
    st.markdown("#### Use in ML or AI Systems")

    with st.expander("Dataset Use(s)", expanded=True):
        if "ml_ai_use_cases_options" not in state:
            state["ml_ai_use_cases_options"] = [
                "Training",
                "Testing",
                "Validation",
                "Development or Production Use",
                "Fine Tuning"
            ]
        for v in data["dataset_use_cases"]:
            if v not in state["ml_ai_use_cases_options"]:
                state["ml_ai_use_cases_options"].append(v)
        data["dataset_use_cases"] = st.multiselect(
            "Select **all applicable**",
            options=state["ml_ai_use_cases_options"],
            default=data["dataset_use_cases"],
            key="data_editor_dataset_use_cases"
        )
        custom = st.text_input(
            "Add custom use case (optional)",
            key="data_editor_dataset_use_cases_custom"
        )
        if custom and custom not in state["ml_ai_use_cases_options"]:
            state["ml_ai_use_cases_options"].append(custom)
            st.session_state["dataset_use_cases_custom"] = ""
            st.rerun()

    with st.expander("Notable Feature(s)", expanded=True):
        st.markdown("Describe any notable feature distributions or relationships "
                    "between individual instances made explicit.")
        st.markdown("Include links to servers where readers can explore the data on their own.")

        data["notable_feature_sets"]["exploration_demo"] = st.text_area(
            "Link to server or demo.",
            value=data["notable_feature_sets"]["exploration_demo"],
            key="data_editor_ml_ai_exploration_demo"
        )

        for i, feature in enumerate(data["notable_feature_sets"]["notable_fields"]):
            with st.container(border=True):
                feature["name"] = st.text_input(
                    "Field Name", value=feature["name"],
                    key=f"ml_ai_field_name_{i}"
                )
                feature["description"] = st.text_input(
                    "Description", value=feature["description"],
                    key=f"ml_ai_field_desc_{i}"
                )
                if st.button("Remove", key=f"ml_ai_field_remove_{i}"):
                    data["notable_feature_sets"]["notable_fields"].pop(i)
                    st.rerun()
        if st.button("+ Add Notable Field", key="data_editor_ml_ai_field_add"):
            data["notable_feature_sets"]["notable_fields"].append({"name": "", "description": ""})
            st.rerun()
        show_caption(
            data["notable_feature_sets"],
            "Provide a caption for the above table or visualization.",
            "ml_ai_notable_fields_caption"
        )
        show_notes(
            data["notable_feature_sets"],
            ("Use additional notes to capture any other relevant information or "
             "considerations."),
            "ml_ai_notable_fields_notes"
        )

    with st.expander("Usage Guideline(s)", expanded=True):
        st.markdown("Summarize usage guidelines or policies that consumers should be aware of.")

        data["usage_guidelines"]["guidelines"] = st.text_area(
            "Usage Guidelines", value=data["usage_guidelines"]["guidelines"],
            key="data_editor_ml_ai_usage_guidelines"
        )
        data["usage_guidelines"]["approval_steps"] = st.text_area(
            "Approval Steps", value=data["usage_guidelines"]["approval_steps"],
            key="data_editor_ml_ai_usage_approval_steps"
        )
        data["usage_guidelines"]["reviewer"] = st.text_input(
            "Reviewer", value=data["usage_guidelines"]["reviewer"],
            key="data_editor_ml_ai_usage_reviewer"
        )
        show_notes(
            data["usage_guidelines"],
            ("Use additional notes to capture any other relevant information or "
                "considerations."),
            "ml_ai_usage_guidelines_notes"
        )

    with st.expander("Distribution(s)", expanded=True):
        st.markdown("Describe the recommended splits and corresponding criteria.")

        display_df = pd.DataFrame({
                "Set": [k.capitalize() for k in data["distributions"]["table"]],
                "Number of data points": list(data["distributions"]["table"].values())
            })

        edited_df = st.data_editor(
            display_df,
            column_config={
                "Set": st.column_config.TextColumn("Set", disabled=True),
                "Number of data points": st.column_config.TextColumn("Number of data points"),
            },
            hide_index=True,
            width='stretch',
            key="data_editor_ml_ai_distributions_table"
        )

        for i, key in enumerate(data["distributions"]["table"]):
            data["distributions"]["table"][key] = edited_df.loc[i, "Number of data points"]

        show_caption(
            data["distributions"],
            "Provide a caption for the above table or visualization.",
            "ml_ai_distributions_caption"
        )
        show_notes(
            data["distributions"],
            ("Use additional notes to capture any other relevant information or "
             "considerations."),
            "ml_ai_distributions_notes"
        )

    with st.expander("Known Correlation(s)", expanded=True):
        st.markdown("Summarize any known correlations with "
                    "the indicated features in this dataset.")

        for i, correlation in enumerate(
            data["known_correlations"]
        ):
            st.markdown(f"Known Correlation {i+1}")
            col1, col2 = st.columns([0.5, 0.5])
            with col1:
                correlation["fields"][0] = st.text_input(
                    f"Field 1 of Known Correlation {i+1}",
                    value=correlation["fields"][0],
                    key=f"known_correlation_extended_use_{i}_field_1"
                )
            with col2:
                correlation["fields"][1] = st.text_input(
                    f"Field 2 of Known Correlation {i+1}",
                    value=correlation["fields"][1],
                    key=f"known_correlation_extended_use_{i}_field_2"
                )
            correlation["description"] = st.text_area(
                "Description - Summarize here.",
                value=correlation["description"],
                key=f"known_correlation_extended_use_{i}_description"
            )
            correlation["impact_on_dataset_use"] = st.text_area(
                "Impact on dataset use - Summarize here.",
                value=correlation["impact_on_dataset_use"],
                key=f"known_correlation_extended_use_{i}_impact_on_use"
            )
            correlation["risks_from_correlation"] = st.text_area(
                "Risks from correlation - Summarize here. "
                "Include recommended mitigative steps if available.",
                value=correlation["risks_from_correlation"],
                key=f"known_correlation_extended_use_{i}_risks_from_correlation"
            )
            show_notes(
                correlation,
                ("Use additional notes to capture any other relevant information or "
                 "considerations."),
                key=f"known_correlation_extended_use_{i}_notes"
            )
            if st.button(
                f"Remove Known Correlation {i+1}",
                key=f"known_correlation_extended_use_remove_{i}"
            ):
                log.info(
                    "[Data Card Editor] Removing known correlation: %s",
                    correlation
                )
                data["known_correlations"].pop(i)
                st.rerun()
        if st.button(
            "+ Add Known Correlation",
            key="data_editor_known_correlation_extended_use_add"
        ):
            data["known_correlations"].append(
                {"fields": ["", ""], "description": "",
                 "impact_on_dataset_use": "", "risks_from_correlation":"", "notes": ""}
            )
            st.rerun()

    with st.expander("Split Statistics", expanded=True):
        st.markdown("Provide the sizes of each split. As appropriate, provide any "
                    "descriptive statistics for features.")

        data["split_statistics"]["table"] = st.data_editor(
            pd.DataFrame(data["split_statistics"]["table"]),
            column_config={
                "statistic": st.column_config.TextColumn("Statistic"),
                "train": st.column_config.NumberColumn("Train"),
                "test": st.column_config.NumberColumn("Test"),
                "validation": st.column_config.NumberColumn("Validation"),
                "dev": st.column_config.NumberColumn("Dev"),
            },
            hide_index=True,
            width='stretch',
            num_rows="dynamic",
            key="data_editor_split_statistics_table"
        ).to_dict(orient="records")

        data["split_statistics"]["caption"] = st.text_input(
            "Caption", value=data["split_statistics"]["caption"],
            key="data_editor_split_statistics_caption"
        )

def _render_breakdown_section(label, key, data):
    """Renders the repeated breakdown block for each transformation type."""

    with st.expander(label, expanded=False):

        section = data["breakdown"][key]

        with st.expander("Summary", expanded=True):
            st.markdown("What was done? Which features or "
                        "fields were affected?")
            section["summary"] = st.text_area(
                "Summarize here. Include links where available.",
                value=section["summary"],
                key=f"trans_{key}_summary",
                label_visibility="collapsed"
            )

            # Fields
            with st.expander("Fields", expanded=True):
                for i, field in enumerate(section["fields"]):
                    c1, c2, c3 = st.columns([2, 2, 1])
                    field["name"] = c1.text_input(
                        "Field Name",
                        value=field["name"],
                        key=f"trans_{key}_field_name_{i}"
                    )
                    field["count"] = c2.text_input(
                        "Count or Description",
                        value=field["count"],
                        key=f"trans_{key}_field_count_{i}"
                    )
                    c3.write("")
                    c3.write("")
                    if c3.button("Remove", key=f"trans_{key}_field_remove_{i}"):
                        section["fields"].pop(i)
                        st.rerun()
                if st.button("+ Add Field", key=f"trans_{key}_field_add"):
                    section["fields"].append({"name": "", "count": ""})
                    st.rerun()

        # Methods
        with st.expander("Method(s) Used", expanded=True):
            st.markdown("What methods were used?")
            section["methods"]["summary"] = st.text_area(
                "Methods summary",
                value=section["methods"]["summary"],
                key=f"trans_{key}_methods_summary",
                label_visibility="collapsed"
            )
            st.markdown("*Platforms, tools, or libraries*")
            for i, platform in enumerate(section["methods"]["platforms"]):
                c1, c2, c3 = st.columns([2, 3, 1])
                platform["name"] = c1.text_input(
                    "Name",
                    value=platform["name"],
                    key=f"trans_{key}_plat_name_{i}"
                )
                platform["description"] = c2.text_input(
                    "Description",
                    value=platform["description"],
                    key=f"trans_{key}_plat_desc_{i}"
                )
                c3.write("")
                c3.write("")
                if c3.button("Remove", key=f"trans_{key}_plat_remove_{i}"):
                    section["methods"]["platforms"].pop(i)
                    st.rerun()
            if st.button("+ Add Platform", key=f"trans_{key}_plat_add"):
                section["methods"]["platforms"].append({"name": "", "description": ""})
                st.rerun()

        # Comparative Summary
        with st.expander("Comparative Summary", expanded=True):
            st.markdown("Why was this method used over others?")
            section["comparative"]["summary"] = st.text_area(
                "Comparative summary",
                value=section["comparative"]["summary"],
                key=f"trans_{key}_comp_summary",
                label_visibility="collapsed"
            )
            section["comparative"]["table"] = st.data_editor(
                pd.DataFrame(section["comparative"]["table"]),
                column_config={
                    "field": st.column_config.TextColumn("Field Name"),
                    "before": st.column_config.TextColumn("Before"),
                    "after": st.column_config.TextColumn("After"),
                },
                hide_index=True,
                width='stretch',
                num_rows="dynamic",
                key=f"trans_{key}_comp_table"
            ).to_dict(orient="records")
            show_caption(
                section["comparative"],
                "Provide a caption for the above table or visualization.",
                f"trans_{key}_comp_caption"
            )
            show_notes(
                section["comparative"],
                "Additional Notes",
                f"trans_{key}_comp_notes"
            )

        # Risks
        with st.expander("Residual & Other Risk(s)", expanded=True):
            st.markdown("What risks were introduced because of "
                        "this transformation? Which risks were "
                        "mitigated?")
            section["risks"]["summary"] = st.text_area(
                "Summarize here. Include links and metrics where applicable.",
                value=section["risks"]["summary"],
                key=f"trans_{key}_risk_summary"
            )
            for i, risk in enumerate(section["risks"]["list"]):
                c1, c2, c3 = st.columns([2, 4, 1])
                risk["type"] = c1.text_input(
                    "Risk Type",
                    value=risk["type"],
                    key=f"trans_{key}_risk_type_{i}"
                )
                risk["description"] = c2.text_input(
                    "Description + Mitigations",
                    value=risk["description"],
                    key=f"trans_{key}_risk_desc_{i}"
                )
                c3.write("")
                c3.write("")
                if c3.button("Remove", key=f"trans_{key}_risk_remove_{i}"):
                    section["risks"]["list"].pop(i)
                    st.rerun()
            if st.button("+ Add Risk", key=f"trans_{key}_risk_add"):
                section["risks"]["list"].append({"type": "", "description": ""})
                st.rerun()

        # Human Oversight
        with st.expander("Human Oversight Measure(s)", expanded=True):
            st.markdown("What human oversight measures, "
                        "including additional testing, "
                        "investigations and approvals were "
                        "taken due to this transformation?")
            section["human_oversight"] = st.text_area(
                "Human oversight- Summarize here",
                value=section["human_oversight"],
                key=f"trans_{key}_oversight",
                label_visibility="collapsed"
            )

        # Additional Considerations
        with st.expander("Additional Considerations", expanded=True):
            st.markdown("What additional considerations were made?")
            section["additional_considerations"] = st.text_area(
                "Additional considerations",
                value=section["additional_considerations"],
                key=f"trans_{key}_additional",
                label_visibility="collapsed"
            )

### TABS CONTENT ###

def show_summary_tab(state):
    st.markdown("### Summary")

    st.markdown("#### Dataset Name")
    state["card_json"]["summary"]["dataset_name"] = st.text_input(
        "Dataset Name",
        value=state["card_json"]["summary"].get("dataset_name",""),
        key="data_editor_dataset_name_input"
    )

    st.markdown("#### Dataset Description")
    state["card_json"]["summary"]["dataset_description"] = st.text_area(
        "Dataset Description",
        value=state["card_json"]["summary"].get("dataset_description",""),
        key="data_editor_dataset_description_input"
    )

    st.markdown("#### Dataset Link")
    state["card_json"]["summary"]["dataset_link"] = st.text_input(
        "Dataset Link",
        value=state["card_json"]["summary"].get("dataset_link",""),
        key="data_editor_dataset_link_input"
    )

    st.markdown("#### Data Card Authors")

    roles = ["Owner", "Contributor", "Manager"]

    members = state["card_json"]["summary"]["datacard_authors"]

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

    if st.button("+ Add member", key="data_editor_member_add"):
        log.info("[Data Card Editor] Adding a member")
        members.append({"name": "", "team": "", "role": roles[0]})
        st.rerun()

def show_authorship_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Authorship")
    state["card_json"]["authorship"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["authorship"]["display"],
        key="data_editor_authorship_display_input",
        width='stretch'
    )

    st.markdown("#### Publishers")

    with st.expander("Publishing Organization(s)", expanded=True):

        orgs = st.text_input(
            "Publisher Organization(s) (separate multiple organizations with a ';')",
            value="; ".join(
                publisher
                for publisher in state["card_json"]["authorship"]["publishers"].get(
                    "publishing_organizations", ""
                )
            ),
            key="data_editor_publishers_input"
        )

        state["card_json"]["authorship"]["publishers"]["publishing_organizations"] = (
            orgs.replace(" ","").split(";") if orgs else []
        )

    with st.expander("Industry Type(s)", expanded=True):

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

        for industry in state["card_json"]["authorship"]["publishers"].get("industry_types", []):
            if industry not in options:
                options.append(industry)

        selected_industries = st.multiselect(
            "Select **all applicable** industry types "
            "to which the publishing organizations belong:",
            options=options,
            default=state["card_json"]["authorship"]["publishers"].get("industry_types", [])
        )

        state["card_json"]["authorship"]["publishers"]["industry_types"] = {
            industry: state["card_json"]["authorship"]["publishers"]["industry_types"].get(
                industry,
                ""
            )
            for industry in selected_industries
        }

        for option in state["card_json"]["authorship"]["publishers"]["industry_types"]:
            if "(please specify)" in option:
                state["card_json"]["authorship"]["publishers"]["industry_types"][option] = (
                    st.text_input(
                        f"Details for: {option}",
                        value=(
                            state["card_json"]["authorship"]["publishers"]
                            ["industry_types"][option]
                        ),
                        key=f"spec_{option}"
                    )
                )

    with st.expander("Contact Detail(s)", expanded=True):
        with st.container(border=True):
            state["card_json"]["authorship"]["publishers"]["contact_details"]["publishing_poc"] = (
                st.text_input(
                    "Publishing POC",
                    value=state["card_json"]["authorship"]["publishers"]["contact_details"].get(
                        "publishing_poc",""
                    ),
                    key="data_editor_publisher_poc_input"
                )
            )

            state["card_json"]["authorship"]["publishers"]["contact_details"]["affiliation"] = (
                st.text_input(
                    "Affiliation",
                    value=state["card_json"]["authorship"]["publishers"]["contact_details"].get(
                        "affiliation",""
                    ),
                    key="data_editor_publisher_poc_affiliation_input"
                )
            )

            state["card_json"]["authorship"]["publishers"]["contact_details"]["contact"] = (
                st.text_input(
                    "Contact",
                    value=state["card_json"]["authorship"]["publishers"]["contact_details"].get(
                        "contact",""
                    ),
                    key="data_editor_publisher_poc_contact_input"
                )
            )

            state["card_json"]["authorship"]["publishers"]["contact_details"]["mailing_list"] = (
                st.text_input(
                    "Mailing List",
                    value=state["card_json"]["authorship"]["publishers"]["contact_details"].get(
                        "mailing_list",""
                    ),
                    key="data_editor_publisher_poc_mailing_list_input"
                )
            )

            state["card_json"]["authorship"]["publishers"]["contact_details"]["website"] = (
                st.text_input(
                    "Website",
                    value=state["card_json"]["authorship"]["publishers"]["contact_details"].get(
                        "website",""
                    ),
                    key="data_editor_publisher_poc_website_input"
                )
            )

    st.markdown("#### Dataset Owners")

    with st.expander("Team(s)", expanded=True):

        teams = st.text_input(
            "Provide the names of the groups or team(s) "
            "that own the dataset (separated with a ';')",
            value="; ".join(
                publisher
                for publisher in state["card_json"]["authorship"]["dataset_owners"].get(
                    "teams",""
                )
            ),
            key="data_editor_teams_input"
        )

        state["card_json"]["authorship"]["dataset_owners"]["teams"] = (
            teams.replace(" ","").split(";") if teams else []
        )

    with st.expander("Contact Detail(s)", expanded=True):

        with st.container(border=True):
            owners = st.text_input(
                "Provide the names of the dataset owners (separated with a ';')",
                value="; ".join(
                    publisher
                    for publisher in state["card_json"]["authorship"]["dataset_owners"]["contact_details"].get(
                        "dataset_owners",""
                    )
                ),
                key="data_editor_owners_input"
            )

            (
                state["card_json"]["authorship"]["dataset_owners"]
                ["contact_details"]["dataset_owners"]
            ) = (
                owners.replace(" ","").split(";") if owners else []
            )

            state["card_json"]["authorship"]["dataset_owners"]["contact_details"]["affiliation"] = (
                st.text_input(
                    "Provide the affiliation of the dataset owners",
                    value=state["card_json"]["authorship"]["dataset_owners"]["contact_details"].get(
                        "affiliation",""
                    ),
                    key="data_editor_dataset_owners_affiliation_input"
                )
            )

            state["card_json"]["authorship"]["dataset_owners"]["contact_details"]["contact"] = (
                st.text_input(
                    "Provide the email of the dataset owner",
                    value=state["card_json"]["authorship"]["dataset_owners"]["contact_details"].get(
                        "contact",""
                    ),
                    key="data_editor_dataset_owners_contact_input"
                )
            )

            state["card_json"]["authorship"]["dataset_owners"]["contact_details"]["group_email"] = (
                st.text_input(
                    "Provide a link to the mailing-list@server.com for the dataset owner team",
                    value=state["card_json"]["authorship"]["dataset_owners"]["contact_details"].get(
                        "group_email",""
                    ),
                    key="data_editor_dataset_owners_group_email_input"
                )
            )

            state["card_json"]["authorship"]["dataset_owners"]["contact_details"]["website"] = (
                st.text_input(
                    "Provide a link to the website of the dataset owner team",
                    value=state["card_json"]["authorship"]["dataset_owners"]["contact_details"].get(
                        "website",""
                    ),
                    key="data_editor_dataset_owners_website_input"
                )
            )

    with st.expander("Author(s)", expanded=True):

        authors = state["card_json"]["authorship"]["dataset_owners"]["authors"]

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

        if st.button("+ Add author", key="data_editor_author_add"):
            log.info("[Data Card Editor] Adding a member")
            authors.append({"name": "", "title": "", "affiliation": "", "year": 2026})
            st.rerun()

    st.markdown("#### Funding Sources")

    with st.expander("Institution(s)", expanded=True):
        institutions = st.text_input(
            "Provide the names of the funding institution(s) (separated with a ';')",
            value="; ".join(
                institution for institution \
                in state["card_json"]["authorship"]["funding_sources"].get(
                    "institutions",
                    ""
                )
            ),
            key="data_editor_institutions_input"
        )
        state["card_json"]["authorship"]["funding_sources"]["institutions"] = (
            institutions.replace(" ","").split(";") if institutions else []
        )

    with st.expander("Funding or Grant Summary(ies)", expanded=True):
        state["card_json"]["authorship"]["funding_sources"]["funding_or_grant_summaries"] = (
            st.text_area(
                ("Provide a short summary of programs or projects that may have funded "
                 "the creation, collection, or curation of the dataset."),
                value=state["card_json"]["authorship"]["funding_sources"].get(
                    "funding_or_grant_summaries",
                    ""
                ),
                key="data_editor_funding_summaries_input"
            )
        )

        show_notes(
            state["card_json"]["authorship"]["funding_sources"],
            "Use notes to capture any other relevant information or considerations. (optional)",
            "funding_sources_notes_input"
        )

def show_dataset_overview_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Dataset Overview")
    state["card_json"]["dataset_overview"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["dataset_overview"]["display"],
        key="data_editor_dataset_overview_display_input",
        width='stretch'
    )

    with st.expander("Data Subjects", expanded=True):

        if "data_subjects_options" not in state:
            state["data_subjects_options"] = [
                "Sensitive Data about people",
                "Non-Sensitive Data about people",
                "Data about natural phenomena",
                "Data about places and objects",
                "Synthetically generated data",
                "Data about systems or products and their behaviors",
                "Unknown"
            ]

        card_overview = state["card_json"]["dataset_overview"]

        for v in card_overview["data_subjects"]:
            if v not in state["data_subjects_options"]:
                state["data_subjects_options"].append(v)

        card_overview["data_subjects"] = st.multiselect(
            "Select ***all applicable*** subjects contained the dataset",
            options=state["data_subjects_options"],
            default=card_overview["data_subjects"],
        )

        custom = st.text_input("Add custom data subject", placeholder="Type and press Enter")

        if custom and custom not in state["data_subjects_options"]:
            log.info("[Data Card Editor] Adding custom data subject: %s", custom)
            state["data_subjects_options"].append(custom)
            st.rerun()

    with st.expander("Dataset Snapshot", expanded=True):

        data = card_overview["dataset_snapshot"].copy()
        data.pop("caption", None)
        data.pop("notes", None)

        st.table(
            data,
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

    with st.expander("Content Description", expanded=True):
        card_overview["content_description"]["description"] = st.text_area(
            "Provide a short description of the content in a data point:",
            value=card_overview["content_description"]["description"],
            key="data_editor_content_description_input"
        )
        show_notes(
            card_overview["content_description"],
            "Notes about the content description (optional)",
            "content_description_notes_input"
        )

    with st.expander("Description Statistics", expanded=True):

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

    with st.expander("Sensitivity Type(s)", expanded=True):

        if "sensitivity_options" not in state:
            state["sensitivity_options"] = [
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

        for v in card_sensitivity["sensitivity_types"]:
            if v not in state["sensitivity_options"]:
                state["sensitivity_options"].append(v)

        card_sensitivity["sensitivity_types"] = (
            st.multiselect(
                "Select ***all applicable*** data types present in the dataset",
                options=state["sensitivity_options"],
                default=card_sensitivity["sensitivity_types"],
            )
        )

        custom = st.text_input("Add custom type", placeholder="Type and press Enter")

        if custom and custom not in state["sensitivity_options"]:
            log.info("[Data Card Editor] Adding custom data type: %s", custom)
            state["sensitivity_options"].append(custom)
            st.rerun()

    intentional_fields=card_sensitivity["fields_with_sensitive_data"]["intentionally_collected"]
    unintentional_fields=(
        card_sensitivity["fields_with_sensitive_data"]["unintentionally_collected"]
    )

    with st.expander("Intentionally Collected Sensitive Data", expanded=True):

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

            if st.button("+ Add field", key="data_editor_intentionally_collected_add"):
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

            if st.button("+ Add field", key="data_editor_unintentionally_collected_add"):
                unintentional_fields.append({"field_name": "", "description": ""})
                st.rerun()

        show_notes(
            card_sensitivity["fields_with_sensitive_data"],
            "Use additional notes to capture any other relevant information or considerations.",
            "fields_with_sensitive_data_notes_input"
        )

    with st.expander("Security and Privacy Handling", expanded=True):

        card_sensitivity["security_and_privacy_handling"]["summary_methods"] = st.text_area(
            "Summarize the measures or steps to handle sensitive data in this dataset.",
            value=card_sensitivity["security_and_privacy_handling"]["summary_methods"],
            key="data_editor_security_and_privacy_handling_input"
        )

        show_notes(
            card_sensitivity["security_and_privacy_handling"],
            "Use additional notes to capture any other relevant information or considerations.",
            "security_and_privacy_handling_notes_input"
        )

    with st.expander("Risk Type(s)", expanded=True):

        if "risk_type_options" not in state:
            state["risk_type_options"] = [
                "Direct Risk",
                "Indirect Risk",
                "Residual Risk",
                "No Known Risks"
            ]

        for v in card_sensitivity["risk_types"]:
            if v not in state["risk_type_options"]:
                state["risk_type_options"].append(v)

        card_sensitivity["risk_types"] = (
            st.multiselect(
                "Select ***all applicable*** risk types present in the dataset",
                options=state["risk_type_options"],
                default=card_sensitivity["risk_types"],
            )
        )

        custom = st.text_input(
            "Add custom type",
            placeholder="Type and press Enter",
            key="data_editor_custom_risk_type_input"
        )

        if custom and custom not in state["risk_type_options"]:
            log.info("[Data Card Editor] Adding custom risk type: %s", custom)
            state["risk_type_options"].append(custom)
            st.rerun()

    with st.expander("Supplemental Link(s)", expanded=True):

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

            if st.button("+ Add link", key="data_editor_link_add"):
                supplemental_links.append({"name": "", "link": ""})
                st.rerun()

    with st.expander("Risk(s) and mitigation(s)", expanded=True):

        card_sensitivity["risks_and_mitigations"]["summary"] = st.text_area(
            ("Summarize the steps taken to identify and "
            "mitigate risks from PII or sensitive information."),
            value=card_sensitivity["risks_and_mitigations"]["summary"],
            key="data_editor_risks_and_mitigations_summary_input"
        )

        with st.container(border=True):
            risks_and_mitigations = card_sensitivity["risks_and_mitigations"]["risk_entries"]
            for i, entry in enumerate(risks_and_mitigations):
                col1, col2, col3 = st.columns([4,4,1])
                with col1:
                    entry["type"] = st.text_input(
                        "Risk type",
                        value=entry["type"],
                        key=f"risk_{i}"
                    )
                with col2:
                    entry["description_mitigations"] = st.text_input(
                        "Description + Mitigations",
                        value=entry["description_mitigations"],
                        key=f"mitigation_{i}"
                    )
                with col3:
                    st.write("")
                    st.write("")
                    if st.button("Remove", key=f"risk_mitigation_remove_{i}"):
                        risks_and_mitigations.pop(i)
                        st.rerun()
            if st.button("+ Add risk/mitigation", key="data_editor_risk_mitigation_add"):
                risks_and_mitigations.append({"risk": "", "mitigation": ""})
                st.rerun()

        show_notes(
            card_sensitivity["risks_and_mitigations"],
            "Use additional notes to capture any other relevant information or considerations.",
            "risks_and_mitigations_notes_input"
        )

    st.markdown("#### Dataset Version and Maintenance")

    card_maintenence = card_overview["dataset_version_and_maintenance"]

    with st.expander("Maintenance Status", expanded=True):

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
            key="data_editor_maintenance_status_input"
        )

    with st.expander("Version Details", expanded=True):
        with st.container(border=True):
            st.markdown("Provide details about **this** version of the dataset")
            card_maintenence["version_details"]["current_version"] = st.text_input(
                "Version",
                value=card_maintenence["version_details"]["current_version"],
                key="data_editor_current_version_input"
            )

            card_maintenence["version_details"]["last_updated"] = st.text_input(
                "Last Updated Date",
                value=card_maintenence["version_details"]["last_updated"],
                key="data_editor_last_updated_input"
            )

            card_maintenence["version_details"]["release_date"] = st.text_input(
                "Release Date",
                value=card_maintenence["version_details"]["release_date"],
                key="data_editor_release_date_input"
            )

    with st.expander("Maintenance Plan", expanded=True):
        with st.container(border=True):
            st.markdown("Summarize the maintenance plan for the dataset:")
            card_maintenence["maintenance_plan"]["summary"] = st.text_area(
                "Summarize here. Include links and metrics where applicable.",
                value=card_maintenence["maintenance_plan"]["summary"],
                key="data_editor_maintenance_plan_summary_input"
            )

            card_maintenence["maintenance_plan"]["versioning"] = st.text_area(
                ("Versioning - Summarize here. Include information about criteria for "
                "versioning the dataset."),
                value=card_maintenence["maintenance_plan"]["versioning"],
                key="data_editor_maintenance_plan_versioning_input"
            )

            card_maintenence["maintenance_plan"]["updates"] = st.text_area(
                ("Updates - Summarize here. Include information about criteria for refreshing "
                "or updating the dataset."),
                value=card_maintenence["maintenance_plan"]["updates"],
                key="data_editor_maintenance_plan_updates_input"
            )

            card_maintenence["maintenance_plan"]["errors"] = st.text_area(
                ("Errors - Summarize here. Include information about criteria for refreshing "
                "or updating the dataset."),
                value=card_maintenence["maintenance_plan"]["errors"],
                key="data_editor_maintenance_plan_errors_input"
            )

            card_maintenence["maintenance_plan"]["feedback"] = st.text_area(
                ("Feedback - Summarize here. Include information about how to submit feedback "
                "or issues about the dataset."),
                value=card_maintenence["maintenance_plan"]["feedback"],
                key="data_editor_maintenance_plan_feedback_input"
            )

            show_notes(
                card_maintenence["maintenance_plan"],
                "Use additional notes to capture any other relevant information or considerations.",
                "maintenance_plan_notes_input"
            )

    with st.expander("Next Planned Update(s)", expanded=True):
        with st.container(border=True):
            st.markdown("Provide details about the next planned update:")
            card_maintenence["next_planned_updates"]["version_affected"] = st.text_input(
                "Version Affected",
                value=card_maintenence["next_planned_updates"]["version_affected"],
                key="data_editor_next_planned_update_version_affected_input"
            )

            card_maintenence["next_planned_updates"]["next_data_update"] = st.text_area(
                "Next Data Update",
                value=card_maintenence["next_planned_updates"]["next_data_update"],
                key="data_editor_next_planned_update_next_data_update_input"
            )

            card_maintenence["next_planned_updates"]["next_version"] = st.text_area(
                "Next Version",
                value=card_maintenence["next_planned_updates"]["next_version"],
                key="data_editor_next_planned_update_next_version_input"
            )

            card_maintenence["next_planned_updates"]["next_version_update"] = st.text_input(
                "Next Version Update",
                value=card_maintenence["next_planned_updates"]["next_version_update"],
                key="data_editor_next_planned_update_next_version_update_input"
            )

    with st.expander("Expected Change(s)", expanded=True):
        with st.container(border=True):
            st.markdown("Summarize the expected changes in the next planned update:")
            card_maintenence["expected_changes"]["updates_to_data"] = st.text_area(
                "Updates to Data - Summarize here. Include links as appropriate.", 
                # , charts, and visualizations as appropriate - NOT YET IMPLEMENTED
                value=card_maintenence["expected_changes"]["updates_to_data"],
                key="data_editor_expected_changes_updates_to_data_input"
            )
            card_maintenence["expected_changes"]["updates_to_dataset"] = st.text_area(
                "Updates to Dataset - Summarize here. Include links as appropriate.",
                # , charts, and visualizations as appropriate - NOT YET IMPLEMENTED
                value=card_maintenence["expected_changes"]["updates_to_dataset"],
                key="data_editor_expected_changes_updates_to_dataset_input"
            )

            show_notes(
                card_maintenence["expected_changes"],
                "Use additional notes to capture any other relevant information or considerations.",
                "expected_changes_notes_input"
            )

def show_example_of_data_points_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Example of Data Points")
    state["card_json"]["example_of_data_points"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["example_of_data_points"]["display"],
        key="data_editor_example_of_data_points_display_input",
        width='stretch'
    )

    with st.expander("Primary Data Modality", expanded=True):

        if "data_modality_options" not in state:
            state["data_modality_options"] = [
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

        current_value = state["card_json"]["example_of_data_points"]["primary_data_modality"]

        if current_value not in state["data_modality_options"]:
            state["data_modality_options"].append(current_value)

        state["card_json"]["example_of_data_points"]["primary_data_modality"] = st.selectbox(
            "Select **one**:",
            options=state["data_modality_options"],
            index=state["data_modality_options"].index(current_value)
                    if current_value in state["data_modality_options"] \
                    else 2, # default to Tabular Data if current value is not in options
            key="data_editor_primary_data_modality_input"
        )

        custom = st.text_input(
            ("Add custom data subject (in case of Multimodel enter "
             "the modalities as a custom entry)"),
            placeholder="Type and press Enter"
        )

        if custom and custom not in state["data_modality_options"]:
            log.info("[Data Card Editor] Adding custom data modality: %s", custom)
            state["data_modality_options"].append(custom)
            st.rerun()

    with st.expander("Sampling of Data Points", expanded=True):

        with st.container(border=True):
            st.markdown("Provide link(s) to data points or exploratory demos:")
            sampling_links = state["card_json"]["example_of_data_points"]["sampling_of_data_points"]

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

            if st.button("+ Add link", key="data_editor_sampling_add"):
                sampling_links.append({"label": "", "url": ""})
                st.rerun()

    with st.expander("Data Fields", expanded=True):

        state["card_json"]["example_of_data_points"]["data_fields"]["fields"] = st.data_editor(
            state["card_json"]["example_of_data_points"]["data_fields"]["fields"],
            column_config={
                "field_name": st.column_config.TextColumn("Field Name", width="small"),
                "field_type": st.column_config.TextColumn("Type", width="small"),
                "field_description": st.column_config.TextColumn("Description", width="large"),
            },
            width="stretch",
            hide_index=True
        )

        show_caption(
            state["card_json"]["example_of_data_points"]["data_fields"],
            "Caption for the data fields (optional)",
            "data_fields_caption_input"
        )

        show_notes(
            state["card_json"]["example_of_data_points"]["data_fields"],
            ("Use additional notes to capture any other relevant information or considerations"
            " about the data fields. (optional)"),
            "data_fields_notes_input"
        )

    with st.expander("Data Point(s)", expanded=True):

        df = state["dataset"]
        options = [None] + list(df.index)

        st.dataframe(
            state["dataset"],
            width='stretch'
        )

        st.markdown("**Typical Data Point(s)**")

        saved_typical = state["card_json"]["example_of_data_points"]["typical_data_point"].get(
            "example"
        )

        if saved_typical:
            matches_typical = df.index[df.eq(pd.Series(saved_typical)).all(axis=1)].tolist()
            saved_idx_typical = matches_typical[0] if matches_typical else None
        else:
            saved_idx_typical = None

        default_pos_typical = options.index(saved_idx_typical) \
                              if saved_idx_typical in options else 0

        typical_idx = st.selectbox(
            "Select a typical data point",
            options=[None] + list(df.index),
            format_func=lambda i: "None" if i is None else f"Row {i}",
            index=default_pos_typical,
            key="data_editor_typical_data_point_idx"
        )

        if typical_idx is not None:

            state["card_json"]["example_of_data_points"]["typical_data_point"]["example"] = (
                df.loc[typical_idx].to_dict() if typical_idx in df.index else {}
            )

            st.dataframe(df.loc[[typical_idx]], width='stretch', hide_index=True)

        (
            state["card_json"]["example_of_data_points"]
            ["typical_data_point"]["summary"]
        ) = st.text_area(
            "Describe what makes the point typical.",
            value=state["card_json"]["example_of_data_points"]["typical_data_point"]["summary"],
            key="data_editor_typical_data_point_summary_input"
        )

        show_notes(
            state["card_json"]["example_of_data_points"]["typical_data_point"],
            ("Use additional notes to capture any other relevant information "
            "or considerations (optional)"),
            "typical_data_point_notes_input"
        )

        st.markdown("**Atypical Data Point(s)**")

        saved_atypical = state["card_json"]["example_of_data_points"]["atypical_data_point"].get(
            "example"
        )

        if saved_atypical:
            matches_atypical = df.index[df.eq(pd.Series(saved_atypical)).all(axis=1)].tolist()
            saved_idx_atypical = matches_atypical[0] if matches_atypical else None
        else:
            saved_idx_atypical = None

        default_pos_atypical = options.index(saved_idx_atypical) \
                               if saved_idx_atypical in options else 0

        atypical_idx = st.selectbox(
            "Select an atypical data point",
            options=[None] + list(df.index),
            format_func=lambda i: "None" if i is None else f"Row {i}",
            index=default_pos_atypical,
            key="data_editor_atypical_data_point_idx"
        )

        if atypical_idx is not None:
            state["card_json"]["example_of_data_points"]["atypical_data_point"]["example"] = (
                df.loc[atypical_idx].to_dict() if atypical_idx in df.index else {}
            )

            st.dataframe(df.loc[[atypical_idx]], width='stretch', hide_index=True)

        (
            state["card_json"]["example_of_data_points"]
            ["atypical_data_point"]["summary"]
        ) = st.text_area(
            "Describe what makes the point atypical.",
            value=state["card_json"]["example_of_data_points"]["atypical_data_point"]["summary"],
            key="data_editor_atypical_data_point_summary_input"
        )

        show_notes(
            state["card_json"]["example_of_data_points"]["atypical_data_point"],
            ("Use additional notes to capture any other relevant information "
            "or considerations (optional)"),
            "atypical_data_point_notes_input"
        )

def show_motivations_intentions_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Motivations & Intentions")
    state["card_json"]["motivations_intentions"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["motivations_intentions"]["display"],
        key="data_editor_motivations_intentions_display_input",
        width='stretch'
    )

    card_motivations_intentions = state["card_json"]["motivations_intentions"]

    st.markdown("#### Motivations")

    card_motivations = card_motivations_intentions["motivations"]

    with st.expander("Purpose(s)", expanded=True):

        if "purpose_options" not in state:
            state["purpose_options"] = [
                "Monitoring",
                "Research",
                "Production"
            ]

        if card_motivations["purposes"] not in state["purpose_options"]:
            state["purpose_options"].append(card_motivations["purposes"])

        current_value = card_motivations["purposes"]

        card_motivations["purposes"] = st.selectbox(
            "Select **one**:",
            options=state["purpose_options"],
            index=state["purpose_options"].index(current_value)
                    if current_value in state["purpose_options"] \
                    else 0,
            key="data_editor_motivations_purpose_input"
        )

        custom = st.text_input(
            "Add custom purpose",
            placeholder="Type and press Enter",
            key="data_editor_custom_purpose_input"
        )

        if custom and custom not in state["purpose_options"]:
            log.info("[Data Card Editor] Adding custom purpose: %s", custom)
            state["purpose_options"].append(custom)
            st.rerun()

    with st.expander("Domain(s) of Application", expanded=True):

        keywords = st.text_input(
            ("Provide a list of key domains of application that the dataset "
            "has been designed for (separated with a ';')"),
            value="; ".join(card_motivations.get("domains_of_application","")),
            key="data_editor_domains_of_application_input"
        )

        card_motivations["domains_of_application"] = (
            keywords.replace(" ","").split(";") if keywords else []
        )

    with st.expander("Motivating Factor(s)", expanded=True):

        with st.container(border=True):
            st.markdown(
                "Provide a list of motivating factors that influenced the creation of the dataset:"
            )

            motivating_factors = card_motivations["motivating_factors"]

            for i, factor in enumerate(motivating_factors):
                motivating_factors[i] = st.text_input(
                    f"Motivating Factor {i+1}",
                    value=factor,
                    key=f"motivating_factor_{i}"
                )
                if st.button("Remove", key=f"motivating_factor_remove_{i}"):
                    log.info("[Data Card Editor] Removing motivating factor: %s", factor)
                    motivating_factors.pop(i)
                    st.rerun()

            if st.button("+ Add motivating factor", key="data_editor_motivating_factor_add"):
                motivating_factors.append("")
                st.rerun()

    st.markdown("#### Intended Use")

    card_intended_use = card_motivations_intentions["intended_use"]

    with st.expander("Dataset Use(s)", expanded=True):

        if "uses_options" not in state:
            state["uses_options"] = [
                "Safe for production use",
                "Safe for research use",
                "Conditional use - some unsafe applications",
                "Only approved use"
            ]

        if card_intended_use["dataset_uses"] not in state["uses_options"]:
            state["uses_options"].append(card_intended_use["dataset_uses"])

        current_value = card_intended_use["dataset_uses"]

        card_intended_use["dataset_uses"] = st.selectbox(
            "Select **one**:",
            options=state["uses_options"],
            index=state["uses_options"].index(current_value)
                    if current_value in state["uses_options"] \
                    else 0,
            key="data_editor_dataset_uses_input"
        )

        custom = st.text_input(
            "Add custom dataset use",
            placeholder="Type and press Enter",
            key="data_editor_custom_dataset_use_input"
        )

        if custom and custom not in state["uses_options"]:
            log.info("[Data Card Editor] Adding custom dataset use: %s", custom)
            state["uses_options"].append(custom)
            st.rerun()

    with st.expander("Suitable Use Case(s)", expanded=True):

        with st.container(border=True):
            st.markdown("Summarize known suitable and intended use cases of this dataset.")

            suitable_uses = (
                card_intended_use["suitable_use_cases"]["cases"]
            )

            for i, use in enumerate(suitable_uses):
                use["name"] = st.text_input(
                    f"Suitable Use Case {i+1}",
                    value=use["name"],
                    key=f"suitable_use_{i}"
                )
                use["summary"] = st.text_input(
                    f"Summary for Use Case {i+1}",
                    value=use["summary"],
                    key=f"suitable_use_summary_{i}"
                )
                if st.button("Remove", key=f"suitable_use_remove_{i}"):
                    log.info("[Data Card Editor] Removing suitable use case: %s", use)
                    suitable_uses.pop(i)
                    st.rerun()

            if st.button("+ Add suitable use case", key="data_editor_suitable_use_add"):
                suitable_uses.append({"name": "", "summary": ""})
                st.rerun()

            show_notes(
                card_intended_use["suitable_use_cases"],
                ("Use additional notes to capture any specific patterns that readers should"
                "look out for, or other relevant information or considerations."),
                "suitable_use_cases_notes_input"
            )

    with st.expander("Unsuitable Use Case(s)", expanded=True):

        with st.container(border=True):
            st.markdown("Summarize known unsuitable and unintended use cases of this dataset.")

            suitable_uses = (
                card_intended_use["unsuitable_use_cases"]["cases"]
            )

            for i, use in enumerate(suitable_uses):
                use["name"] = st.text_input(
                    f"Unsuitable Use Case {i+1}",
                    value=use["name"],
                    key=f"unsuitable_use_{i}"
                )
                use["summary"] = st.text_input(
                    f"Summary for Use Case {i+1}",
                    value=use["summary"],
                    key=f"unsuitable_use_summary_{i}"
                )
                if st.button("Remove", key=f"unsuitable_use_remove_{i}"):
                    log.info("[Data Card Editor] Removing unsuitable use case: %s", use)
                    suitable_uses.pop(i)
                    st.rerun()

            if st.button("+ Add unsuitable use case", key="data_editor_unsuitable_use_add"):
                suitable_uses.append({"name": "", "summary": ""})
                st.rerun()

            show_notes(
                card_intended_use["unsuitable_use_cases"],
                ("Use additional notes to capture any specific patterns that readers should"
                "look out for, or other relevant information or considerations."),
                "unsuitable_use_cases_notes_input"
            )

    with st.expander("Research and Problem Space(s)", expanded=True):

        card_intended_use["research_and_problem_spaces"] = (
            st.text_area(
                ("Provide a description of the specific problem space "
                "that this dataset intends to address."),
                value=card_intended_use["research_and_problem_spaces"],
                key="data_editor_research_and_problem_spaces_input"
            )
        )

    with st.expander("Citation Guidelines", expanded=True):

        card_intended_use["citation_guidelines"]["description"] = (
            st.text_area(
                ("Provide guidelines and steps for citing this dataset "
                 "in research and/or production."),
                value=card_intended_use["citation_guidelines"]["description"],
                key="data_editor_citation_guidelines_input"
            )
        )

        show_notes(
            card_intended_use["citation_guidelines"],
            ("Use additional notes to capture any specific patterns that readers should look"
            "out for, or other relevant information or considerations."),
            "citation_guidelines_notes_input"
        )

def show_access_retention_wipeout_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Access, Retention & Wipeout")
    state["card_json"]["access_retention_wipeout"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["access_retention_wipeout"]["display"],
        key="data_editor_access_retention_wipeout_display_input",
        width='stretch'
    )

    card_access_retention_wipeout = state["card_json"]["access_retention_wipeout"]

    st.markdown("#### Access")

    card_access = card_access_retention_wipeout["access"]

    with st.expander("Access Type", expanded=True):

        if "access_type_options" not in state:
            state["access_type_options"] = [
                "Internal - Unrestricted",
                "Internal - Restricted",
                "External - Open Acess"
            ]

        if card_access["access_type"] not in state["access_type_options"]:
            state["access_type_options"].append(card_access["access_type"])

        card_access["access_type"] = st.selectbox(
            "Select **one**:",
            options=state["access_type_options"],
            index=state["access_type_options"].index(card_access["access_type"])
                    if card_access["access_type"] in state["access_type_options"]
                    else 0,
            key="data_editor_access_type_input"
        )

        custom = st.text_input(
            "Add custom access type",
            placeholder="Type and press Enter",
            key="data_editor_custom_access_type_input"
        )
        if custom and custom not in state["access_type_options"]:
            log.info("[Data Card Editor] Adding custom access type: %s", custom)
            state["access_type_options"].append(custom)
            st.rerun()

    with st.expander("Documentation Link(s)", expanded=True):

        card_access["documentation_links"] = st.text_area(
            "Provide links that describe documentation to access this dataset",
            value=card_access["documentation_links"],
            key="data_editor_access_documentation_links_input"
        )

    with st.expander("Prerequisite(s)", expanded=True):

        card_access["prerequisites"] = st.text_area(
            "Please describe any required training or prerequisites to access this dataset.",
            value=card_access["prerequisites"],
            key="data_editor_access_prerequisites_input"
        )

    with st.expander("Policy Link(s)", expanded=True):

        card_access["policy_links"] = st.text_area(
            "Provide a link to the access policy",
            value=card_access["policy_links"],
            key="data_editor_access_policy_links_input"
        )

    with st.expander("Access Control List(s)", expanded=True):
        st.markdown("List and summarize any access control lists associated with this dataset."
                    " Include links where necessary.")
        access_control_lists = card_access["access_control_lists"]["lists"]

        for i, acl in enumerate(access_control_lists):
            col1, col2 = st.columns(2)
            with col1:
                acl["name"] = st.text_input(
                    "Access Control List", value=acl["name"], key=f"acl_name_{i}"
                )
            with col2:
                acl["description"] = st.text_input(
                    "Summary and notes",
                    value=acl["description"],
                    key=f"acl_description_{i}"
                )

            if len(access_control_lists) > 1:
                if st.button("Remove", key=f"acl_remove_{i}"):
                    log.info("[Data Card Editor] Removing Access Control List: %s", acl)
                    access_control_lists.pop(i)
                    st.rerun()

        if st.button("+ Add Access Control List", key="data_editor_acl_add"):
            access_control_lists.append({"name": "", "description": ""})
            st.rerun()

        show_notes(
            card_access["access_control_lists"],
            ("Use additional notes to capture any other information "
            "relevant to accessing the dataset."),
            key="data_editor_access_control_lists_notes"
        )

    st.markdown("#### Retention")

    card_retention = card_access_retention_wipeout["retention"]

    with st.expander("Duration", expanded=True):

        card_retention["duration"] = st.text_area(
            "Specify the duration for which this dataset can be retained",
            value=card_retention["duration"],
            key="data_editor_retention_duration_input"
        )

    with st.expander("Policy Summary", expanded=True):
        st.markdown("Summarize the retention policy for this dataset")

        col1, col2 = st.columns([0.2,0.8])
        with col1:
            card_retention["policy_summary"]["retention_plan_id"] = st.text_input(
                "Retention Plan Identifier",
                value=card_retention["policy_summary"]["retention_plan_id"],
                key="data_editor_retention_policy_summary_plan_id_input"
            )
        with col2:
            card_retention["policy_summary"]["summary"] = st.text_area(
                "Summary of Retention Policy",
                value=card_retention["policy_summary"]["summary"],
                key="data_editor_retention_policy_summary_summary_input"
            )

    with st.expander("Process Guide", expanded=True):
        card_retention["process_guide"]["text"] = st.text_area(
            "Summarize any requirements and related steps to retain the dataset",
            value=card_retention["process_guide"]["text"],
            key="data_editor_retention_process_guide_input"
        )
        show_notes(
            card_retention["process_guide"],
            ("Use additional notes to capture any other relevant information or"
            "considerations"),
            key="data_editor_retention_process_guide_notes"
        )

    with st.expander("Exception(s) and Exemption(s)", expanded=True):

        for i, exemption in enumerate(card_retention["exceptions_and_exemptions"]["exemptions"]):
            st.markdown(f"Exception/Exemption {i+1}")

            col1, col2 = st.columns([0.2,0.8])
            with col1:
                exemption["exemption_code"] = st.text_input(
                    "Exemption Code",
                    value=exemption["exemption_code"],
                    key=f"exemption_code_{i}"
                )
            with col2:
                exemption["summary"] = st.text_area(
                    "Summary of Exception/Exemption",
                    value=exemption["summary"],
                    key=f"exemption_summary_{i}"
                )

            if st.button("Remove", key=f"exemption_remove_{i}"):
                log.info("[Data Card Editor] Removing exception/exemption: %s", exemption)
                card_retention["exceptions_and_exemptions"]["exemptions"].pop(i)
                st.rerun()
        if st.button("+ Add Exception/Exemption", key="data_editor_exemption_add"):
            card_retention["exceptions_and_exemptions"]["exemptions"].append(
                {"exemption_code": "", "summary": ""}
            )
            st.rerun()

        show_notes(
            card_retention["exceptions_and_exemptions"],
            "Use additional notes to capture any other relevant information or considerations.",
            key="data_editor_exceptions_and_exemptions_notes"
            )

    st.markdown("#### Wipeout and Deletion")

    card_wipeout = card_access_retention_wipeout["wipeout_and_deletion"]

    with st.expander("Duration", expanded=True):

        card_wipeout["duration"] = st.text_area(
            "Specify the duration after which this dataset should be deleted or wiped out",
            value=card_wipeout["duration"],
            key="data_editor_wipeout_duration_input"
        )

    with st.expander("Deletion Event Summary", expanded=True):

        st.markdown("Summarize the sequence of events and "
                    "allowable processing for data deletion")

        for i, event in enumerate(card_wipeout["deletion_event_summary"]["sequence_of_events"]):
            card_wipeout["deletion_event_summary"]["sequence_of_events"][i] = st.text_input(
                f"Deletion Event {i+1}",
                value=event,
                key=f"deletion_event_{i}"
            )
            if st.button("Remove", key=f"deletion_event_remove_{i}"):
                log.info("[Data Card Editor] Removing deletion event: %s", event)
                card_wipeout["deletion_event_summary"]["sequence_of_events"].pop(i)
                st.rerun()
        if st.button("+ Add Deletion Event", key="data_editor_deletion_event_add"):
            card_wipeout["deletion_event_summary"]["sequence_of_events"].append("")
            st.rerun()

        show_notes(
            card_wipeout["deletion_event_summary"],
            "Use additional notes to capture any other relevant information or considerations.",
            key="data_editor_deletion_event_summary_notes"
        )

    with st.expander("Acceptable Means of Deletion", expanded=True):

        for i, means in enumerate(card_wipeout["acceptable_means_of_deletion"]):
            card_wipeout["acceptable_means_of_deletion"][i] = st.text_input(
                f"Acceptable Means of Deletion {i+1}",
                value=means,
                key=f"acceptable_means_of_deletion_{i}"
            )
            if st.button("Remove", key=f"acceptable_means_of_deletion_remove_{i}"):
                log.info("[Data Card Editor] Removing acceptable means of deletion: %s", means)
                card_wipeout["acceptable_means_of_deletion"].pop(i)
                st.rerun()
        if st.button(
            "+ Add Acceptable Means of Deletion",
            key="data_editor_acceptable_means_of_deletion_add"
        ):
            card_wipeout["acceptable_means_of_deletion"].append("")
            st.rerun()

    with st.expander("Post-Deletion Obligations", expanded=True):
        st.markdown("Summarize the sequence of obligations after a deletion event.")

        sequence_of_obligations = (
            card_wipeout["post_deletion_obligations"]["sequence_of_obligations"]
        )

        for i, obligation in enumerate(sequence_of_obligations):
            sequence_of_obligations[i] = st.text_input(
                f"Post-Deletion Obligation {i+1}",
                value=obligation,
                key=f"post_deletion_obligation_{i}"
            )
            if st.button("Remove", key=f"post_deletion_obligation_remove_{i}"):
                log.info("[Data Card Editor] Removing post-deletion obligation: %s", obligation)
                sequence_of_obligations.pop(i)
                st.rerun()
        if st.button(
            "+ Add Post-Deletion Obligation",
            key="data_editor_post_deletion_obligation_add"
        ):
            sequence_of_obligations.append("")
            st.rerun()

        show_notes(
            card_wipeout["post_deletion_obligations"],
            "Use additional notes to capture any other relevant information or considerations.",
            key="data_editor_post_deletion_obligations_notes"
        )

    with st.expander("Operational Requirement(s)", expanded=True):

        st.markdown("List any wipeout integration operational requirements")

        for i, requirement in enumerate(card_wipeout["operational_requirements"]):
            card_wipeout["operational_requirements"][i] = st.text_input(
                f"Wipeout Operational Requirement {i+1}",
                value=requirement,
                key=f"wipeout_operational_requirement_{i}"
            )
            if st.button("Remove", key=f"wipeout_operational_requirement_remove_{i}"):
                log.info(
                    "[Data Card Editor] Removing wipeout operational requirement: %s",
                    requirement
                )
                card_wipeout["operational_requirements"].pop(i)
                st.rerun()
        if st.button(
            "+ Add Wipeout Operational Requirement",
            key="data_editor_wipeout_operational_requirement_add"
        ):
            card_wipeout["operational_requirements"].append("")
            st.rerun()

    with st.expander("Exceptions and Exemptions", expanded=True):

        st.markdown("Summarize any exceptions and related steps to a deletion event.")

        for i, exemption in enumerate(card_wipeout["exceptions_and_exemptions"]["exemptions"]):
            st.markdown(f"Exception/Exemption {i+1}")

            col1, col2 = st.columns([0.2,0.8])
            with col1:
                exemption["policy_exception_bug"] = st.text_input(
                    "Policy Exception Bug Identifier",
                    value=exemption["policy_exception_bug"],
                    key=f"wipeout_exception_policy_exception_bug_{i}"
                )
            with col2:
                exemption["summary"] = st.text_area(
                    "Summary of Exception/Exemption",
                    value=exemption["summary"],
                    key=f"wipeout_exception_summary_{i}"
                )
            if st.button("Remove", key=f"wipeout_exception_remove_{i}"):
                log.info(
                    "[Data Card Editor] Removing wipeout exception/exemption: %s",
                    exemption
                )
                card_wipeout["exceptions_and_exemptions"]["exemptions"].pop(i)
                st.rerun()
        if st.button("+ Add Exception/Exemption", key="data_editor_wipeout_exception_add"):
            card_wipeout["exceptions_and_exemptions"]["exemptions"].append(
                {"policy_exception_bug": "", "summary": ""}
            )
            st.rerun()

        show_notes(
            card_wipeout["exceptions_and_exemptions"],
            "Use additional notes to capture any other relevant information or considerations.",
            key="data_editor_wipeout_exceptions_and_exemptions_notes"
        )

def show_provenance_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Provenance")
    state["card_json"]["provenance"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["provenance"]["display"],
        key="data_editor_provenance_display_input",
        width='stretch'
    )

    card_prov = state["card_json"]["provenance"]

    _show_collection_section(state, card_prov["collection"])
    _show_collection_criteria_section(card_prov["collection_criteria"])
    _show_relationship_to_source_section(card_prov["relationship_to_source"])
    _show_version_maintenance_section(state, card_prov["version_maintenance"])

def show_human_and_other_sensitive_attributes_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Human and Other Sensitive Attributes")
    state["card_json"]["human_and_other_sensitive_attributes"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["human_and_other_sensitive_attributes"]["display"],
        key="data_editor_human_and_other_sensitive_attributes_display_input",
        width='stretch'
    )

    card_human_and_other_sensitive_attributes = (
        state["card_json"]["human_and_other_sensitive_attributes"]
    )

    with st.expander("Sensitive Human Attribute(s)", expanded=True):
        if "human_attribute_options" not in state:
            state["human_attribute_options"] = [
                "Gender",
                "Socio-economic status",
                "Geography",
                "Language",
                "Age",
                "Culture",
                "Experience or Seniority"
            ]

        for v in card_human_and_other_sensitive_attributes["sensitive_human_attributes"]:
            if v not in state["human_attribute_options"]:
                state["human_attribute_options"].append(v)

        card_human_and_other_sensitive_attributes["sensitive_human_attributes"] = st.multiselect(
            ("Select **all attributes** that are represented "
             "(directly or indirectly) in the dataset."),
            options=state["human_attribute_options"],
            default=card_human_and_other_sensitive_attributes["sensitive_human_attributes"],
            key="data_editor_sensitive_human_attributes_input"
        )

        custom = st.text_input(
            "Add custom sensitive human attribute",
            placeholder="Type and press Enter",
            key="data_editor_custom_sensitive_human_attribute_input"
        )
        if custom and custom not in state["human_attribute_options"]:
            log.info("[Data Card Editor] Adding custom sensitive human attribute: %s", custom)
            state["human_attribute_options"].append(custom)
            st.rerun()

    with st.expander("Intentionality", expanded=True):
        st.markdown("List fields in the dataset that contain human attributes, and "
                    "specify if their collection was intentional or unintentional.")

        _show_intentionality_section(
            "Intentionally Collected Attributes",
            "intentionally_col",
            card_human_and_other_sensitive_attributes["intentionality"]["intentionally_collected"],
            "intentional_notes",
            card_human_and_other_sensitive_attributes["intentionality"]
        )
        _show_intentionality_section(
            "Unintentionally Collected Attributes",
            "unintentionally_col",
            card_human_and_other_sensitive_attributes["intentionality"]["unintentionally_collected"],
            "unintentional_notes",
            card_human_and_other_sensitive_attributes["intentionality"]
        )

    with st.expander("Rationale", expanded=True):
        card_human_and_other_sensitive_attributes["rationale"] = st.text_area(
            ("Describe the motivation, rationale, considerations or approaches"
             "that caused this dataset to include the indicated human attributes."),
            value=card_human_and_other_sensitive_attributes["rationale"],
            key="data_editor_sensitive_human_attributes_rationale_input"
        )

    with st.expander("Source(s)", expanded=True):
        st.markdown("List the sources of the human attributes.")
        sources = card_human_and_other_sensitive_attributes["sources"]["list"]
        for i, attribute in enumerate(sources):
            col1, col2, col3 = st.columns([0.45, 0.45, 0.1])
            with col1:
                attribute["attribute"] = st.text_input(
                    f"Attribute {i+1}",
                    value=attribute["attribute"],
                    key=f"sensitive_human_attribute_source_{i}"
                )
            with col2:
                attribute["source"] = st.text_input(
                    f"Source for Attribute {i+1}",
                    value=attribute["source"],
                    key=f"sensitive_human_attribute_source_source_{i}"
                )
            with col3:
                st.write("")
                st.write("")
                if st.button(
                    "Remove",
                    key=f"sensitive_human_attribute_source_remove_{i}"
                ):
                    log.info(
                        "[Data Card Editor] Removing source: %s for sensitive human attribute: %s",
                        sources["source"], attribute
                    )
                    sources.pop(i)
                    st.rerun()
        if st.button("+ Add Source", key="data_editor_sensitive_human_attribute_source_add"):
            sources.append({"attribute": "", "source": ""})
            st.rerun()
        show_notes(
            card_human_and_other_sensitive_attributes["sources"],
            ("Use additional notes to capture any other relevant information or considerations."),
            key="data_editor_sensitive_human_attributes_sources_notes"
        )

    with st.expander("Methodology Detail(s)", expanded=True):
        st.markdown("Describe the methods used to collect human attributes in the dataset.")
        for i, detail in enumerate(
            card_human_and_other_sensitive_attributes["methodology_details"]
        ):
            st.markdown(f"Methodology Detail {i+1}")
            detail["human_attribute"] = st.text_input(
                f"Human Attribute for Methodology Detail {i+1}",
                value=detail["human_attribute"],
                key=f"methodology_detail_human_attribute_{i}"
            )
            detail["collection_method"] = st.text_area(
                "Describe the collection method here. Include links where necessary",
                value=detail["collection_method"],
                key=f"methodology_detail_collection_method_{i}"
            )
            detail["collection_task"] = st.text_area(
                "Describe the task here. Include links where necessary",
                value=detail["collection_task"],
                key=f"methodology_detail_collection_task_{i}"
            )
            with st.container(border=True):
                for j, platform in enumerate(detail["platforms_tools_or_libraries"]):
                    col1, col2, col3 = st.columns([0.45, 0.45, 0.1])
                    with col1:
                        platform["name"] = st.text_input(
                            "Platform, tools, or libraries",
                            value=platform["name"],
                            key=f"methodology_detail_platform_{i}_{j}"
                        )
                    with col2:
                        platform["description"] = st.text_area(
                            "Write description here",
                            value=platform["description"],
                            key=f"methodology_detail_platform_description_{i}_{j}"
                        )
                    with col3:
                        st.write("")
                        st.write("")
                        if st.button(
                            "Remove",
                            key=f"methodology_detail_platform_remove_{i}_{j}"
                        ):
                            log.info(
                                "[Data Card Editor] Removing platform/tool/library: %s for methodology detail: %s",
                                platform["name"], detail
                            )
                            detail["platforms_tools_or_libraries"].pop(j)
                            st.rerun()
                if st.button(
                    f"+ Add Platform, Tool, or Library for Methodology Detail {i+1}",
                    key=f"methodology_detail_platform_add_{i}"
                ):
                    detail["platforms_tools_or_libraries"].append({"name": "", "description": ""})
                    st.rerun()
            show_notes(
                detail,
                ("Use additional notes to capture any other relevant "
                 "information or considerations."),
                key=f"methodology_detail_{i}_notes"
            )
            if st.button(
                f"Remove Methodology Detail {i+1}",
                key=f"methodology_detail_remove_{i}"
            ):
                log.info(
                    "[Data Card Editor] Removing methodology detail: %s",
                    detail
                )
                card_human_and_other_sensitive_attributes["methodology_details"].pop(i)
                st.rerun()

        if st.button(
            "+ Add Methodology Detail",
            key="data_editor_methodology_detail_add"
        ):
            card_human_and_other_sensitive_attributes["methodology_details"].append(
                {
                    "human_attribute": "",
                    "collection_method": "",
                    "collection_task": "",
                    "platforms_tools_or_libraries": [],
                    "notes": ""
                }
            )

    with st.expander("Distribution(s)", expanded=True):
        st.markdown("Provide basic descriptive statistics for each human attribute, "
                    "noting key takeaways in the caption.")

        _show_distributions_section_human(card_human_and_other_sensitive_attributes)

    with st.expander("Known Correlations", expanded=True):
        st.markdown("Describe any known correlations with the indicated sensitive "
                    "attributes in this dataset.")

        for i, correlation in enumerate(
            card_human_and_other_sensitive_attributes["known_correlations"]
        ):
            st.markdown(f"Known Correlation {i+1}")
            col1, col2 = st.columns([0.5, 0.5])
            with col1:
                correlation["fields"][0] = st.text_input(
                    f"Field 1 of Known Correlation {i+1}",
                    value=correlation["fields"][0],
                    key=f"known_correlation_{i}_field_1"
                )
            with col2:
                correlation["fields"][1] = st.text_input(
                    f"Field 2 of Known Correlation {i+1}",
                    value=correlation["fields"][1],
                    key=f"known_correlation_{i}_field_2"
                )
            correlation["description"] = st.text_area(
                "Description - Summarize here.",
                value=correlation["description"],
                key=f"known_correlation_{i}_description"
            )
            correlation["impact_on_dataset_use"] = st.text_area(
                "Impact on dataset use - Summarize here.",
                value=correlation["impact_on_dataset_use"],
                key=f"known_correlation_{i}_impact_on_use"
            )
            show_notes(
                correlation,
                "Use additional notes to capture any other relevant information or considerations.",
                key=f"known_correlation_{i}_notes"
            )
            if st.button(
                f"Remove Known Correlation {i+1}",
                key=f"known_correlation_remove_{i}"
            ):
                log.info(
                    "[Data Card Editor] Removing known correlation: %s",
                    correlation
                )
                card_human_and_other_sensitive_attributes["known_correlations"].pop(i)
                st.rerun()
        if st.button("+ Add Known Correlation", key="data_editor_known_correlation_add"):
            card_human_and_other_sensitive_attributes["known_correlations"].append(
                {"fields": ["", ""], "description": "", "impact_on_dataset_use": "", "notes": ""}
            )
            st.rerun()

    with st.expander("Risk(s) and Mitigation(s)", expanded=True):
        st.markdown("Summarize systemic or residual risks, performance expectations, "
                    "trade-offs and caveats because of human attributes in this dataset.")

        for i, risk in enumerate(
            card_human_and_other_sensitive_attributes["risks_and_mitigations"]
        ):
            st.markdown(f"Risk and Mitigation {i+1}")
            col1, col2 = st.columns([0.2, 0.8])
            with col1:
                risk["human_attribute"] = st.text_input(
                    f"Human Attribute for Risk and Mitigation {i+1}",
                    value=risk["human_attribute"],
                    key=f"risk_and_mitigation_human_attribute_{i}"
                )
            with col2:
                risk["summary"] = st.text_area(
                    f"Summary for Risk and Mitigation {i+1}",
                    value=risk["summary"],
                    key=f"risk_and_mitigation_summary_{i}"
                )
            for j, entry in enumerate(risk["risk_entries"]):
                col1, col2, col3 = st.columns([0.45, 0.45, 0.1])
                with col1:
                    entry["type"] = st.text_input(
                        f"Risk type, Entry {j+1}",
                        value=entry["type"],
                        key=f"risk_and_mitigation_{i}_entry_{j}_type"
                    )
                with col2:
                    entry["description_mitigations"] = st.text_area(
                        "Description + Mitigations",
                        value=entry["description_mitigations"],
                        key=f"risk_and_mitigation_{i}_entry_{j}_description_mitigations"
                    )
                with col3:
                    st.write("")
                    st.write("")
                    if st.button(
                        "Remove",
                        key=f"risk_and_mitigation_{i}_entry_remove_{j}"
                    ):
                        log.info(
                            "[Data Card Editor] Removing risk and mitigation entry: %s for risk and mitigation: %s",
                            entry, risk
                        )
                        risk["risk_entries"].pop(j)
                        st.rerun()
            if st.button(
                f"+ Add Risk and Mitigation Entry for Risk and Mitigation {i+1}",
                key=f"risk_and_mitigation_{i}_entry_add"
            ):
                risk["risk_entries"].append({"type": "", "description_mitigations": ""})
                st.rerun()
            risk["tradeoffs_caveats_and_considerations"] = st.text_area(
                "Trade-offs, caveats, & other considerations",
                value=risk["tradeoffs_caveats_and_considerations"],
                key=f"risk_and_mitigation_{i}_tradeoffs_caveats_and_considerations"
            )
            show_notes(
                risk,
                ("Use additional notes to capture any other "
                "relevant information or considerations."),
                key=f"risk_and_mitigation_{i}_notes"
            )
            if st.button(
                f"Remove Risk and Mitigation {i+1}",
                key=f"risk_and_mitigation_remove_{i}"
            ):
                log.info(
                    "[Data Card Editor] Removing risk and mitigation: %s",
                    risk
                )
                card_human_and_other_sensitive_attributes["risks_and_mitigations"].pop(i)
                st.rerun()

        if st.button(
            "+ Add Risk and Mitigation Entry",
            key="data_editor_risk_and_mitigation_add"
        ):
            card_human_and_other_sensitive_attributes["risks_and_mitigations"].append(
                {
                    "human_attribute": "",
                    "summary": "",
                    "risk_entries": [],
                    "tradeoffs_caveats_and_considerations": "",
                    "notes": ""
                }
            )
            st.rerun()

def show_extended_use_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Extended Use")
    state["card_json"]["extended_use"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["extended_use"]["display"],
        key="data_editor_extended_use_display_input",
        width='stretch'
    )

    card_extended_use = state["card_json"]["extended_use"]

    _show_use_with_other_data(state, card_extended_use["use_with_other_data"])
    _show_forking_and_sampling(state, card_extended_use["forking_and_sampling"])
    _show_use_in_ml_or_ai_systems(state, card_extended_use["use_in_ml_or_ai_systems"])

def show_transformations_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Transformations")
    state["card_json"]["transformations"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["transformations"]["display"],
        key="data_editor_transformations_display_input",
        width='stretch'
    )

    st.info("Fill this section if any transformations were applied in the "
            "creation of your dataset.")

    card_transformations = state["card_json"]["transformations"]

    # --- Synopsis ---
    st.markdown("#### Synopsis")

    # Transformation types applied
    with st.expander("Transformation(s) Applied", expanded=True):
        if "transformation_type_options" not in state:
            state["transformation_type_options"] = [
                "Anomaly Detection", "Cleaning Mismatched Values", "Cleaning Missing Values",
                "Converting Data Types", "Data Aggregation", "Dimensionality Reduction",
                "Joining Input Sources", "Redaction or Anonymization"
            ]

        for v in card_transformations["synopsis"]["types_applied"]:
            if v not in state["transformation_type_options"]:
                state["transformation_type_options"].append(v)

        card_transformations["synopsis"]["types_applied"] = st.multiselect(
            "Select **all applicable** transformations that were applied to the dataset.",
            options=state["transformation_type_options"],
            default=card_transformations["synopsis"]["types_applied"],
            key="data_editor_trans_types_applied"
        )
        custom = st.text_input(
            "Add custom transformation type",
            placeholder="Type and press Enter",
            key="data_editor_custom_transformation_type_input"
        )
        if custom and custom not in state["transformation_type_options"]:
            log.info("[Data Card Editor] Adding custom transformation type: %s", custom)
            state["transformation_type_options"].append(custom)
            st.rerun()

    # Fields Transformed
    with st.expander("Field(s) Transformed", expanded=True):
        st.markdown("Provide the fields in the dataset that were transformed.")
        for i, entry in enumerate(card_transformations["synopsis"]["fields_transformed"]):
            st.markdown(f"*Entry {i + 1}*")
            entry["transformation_type"] = st.text_input(
                "Transformation Type",
                value=entry["transformation_type"],
                key=f"trans_ft_type_{i}"
            )
            entry["fields"] = st.data_editor(
                pd.DataFrame(entry["fields"]),
                column_config={
                    "name": st.column_config.TextColumn("Field Name"),
                    "source": st.column_config.TextColumn("Source Field"),
                    "target": st.column_config.TextColumn("Target Field"),
                },
                hide_index=True,
                width='stretch',
                num_rows="dynamic",
                key=f"trans_ft_fields_{i}"
            ).to_dict(orient="records")
            show_notes(
                entry,
                "Additional Notes",
                f"trans_ft_notes_{i}"
            )
            if st.button("Remove Entry", key=f"trans_ft_remove_{i}"):
                card_transformations["synopsis"]["fields_transformed"].pop(i)
                st.rerun()
            st.divider()
        if st.button("+ Add Transformation Entry", key="data_editor_trans_ft_add"):
            card_transformations["synopsis"]["fields_transformed"].append(
                {
                    "transformation_type": "",
                    "fields": [{"name": "", "source": "", "target": ""}],
                    "notes": ""
                }
            )
            st.rerun()

    # Libraries and Methods
    with st.expander("Library(ies) and Method(s) Used", expanded=True):
        st.markdown("Provide a description of the methods "
                    "used to transform or process the dataset.")

        for i, entry in enumerate(card_transformations["synopsis"]["libraries_methods"]):
            st.markdown(f"*Entry {i + 1}*")
            entry["transformation_type"] = st.text_input(
                "Transformation Type",
                value=entry["transformation_type"],
                key=f"trans_lm_type_{i}"
            )
            entry["method"] = st.text_area(
                "Method description",
                value=entry["method"],
                key=f"trans_lm_method_{i}"
            )
            st.markdown("*Platforms, tools, or libraries*")
            for j, platform in enumerate(entry["platforms"]):
                c1, c2, c3 = st.columns([2, 3, 1])
                platform["name"] = c1.text_input(
                    "Name",
                    value=platform["name"],
                    key=f"trans_lm_plat_name_{i}_{j}"
                )
                platform["description"] = c2.text_input(
                    "Description",
                    value=platform["description"],
                    key=f"trans_lm_plat_desc_{i}_{j}"
                )
                if c3.button("Remove", key=f"trans_lm_plat_remove_{i}_{j}"):
                    entry["platforms"].pop(j)
                    st.rerun()
            if st.button("+ Add Platform", key=f"trans_lm_plat_add_{i}"):
                entry["platforms"].append({"name": "", "description": ""})
                st.rerun()
            entry["results"] = st.text_area(
                "Transformation Results",
                value=entry["results"],
                key=f"trans_lm_results_{i}"
            )
            show_notes(
                entry,
                "Additional Notes",
                f"trans_lm_notes_{i}"
            )
            if st.button("Remove Entry", key=f"trans_lm_remove_{i}"):
                card_transformations["synopsis"]["libraries_methods"].pop(i)
                st.rerun()
            st.divider()
        if st.button("+ Add Library/Method Entry", key="data_editor_trans_lm_add"):
            card_transformations["synopsis"]["libraries_methods"].append(
                {
                    "transformation_type": "",
                    "method": "",
                    "platforms": [],
                    "results": "",
                    "notes": ""
                }
            )
            st.rerun()

    # --- Breakdown ---
    st.markdown("#### Breakdown of Transformations")

    _render_breakdown_section(
        "Cleaning Missing Value(s)",
        "cleaning_missing_values",
        card_transformations
    )
    _render_breakdown_section(
        "Cleaning Mismatched Value(s)",
        "cleaning_mismatched_values",
        card_transformations
    )
    _render_breakdown_section(
        "Anomalies",
        "anomalies",
        card_transformations
    )
    _render_breakdown_section(
        "Dimensionality Reduction",
        "dimensionality_reduction",
        card_transformations
    )
    _render_breakdown_section(
        "Joining Input Sources",
        "joining_input_sources",
        card_transformations
    )
    _render_breakdown_section(
        "Redaction or Anonymization",
        "redaction_anonymization",
        card_transformations
    )

    custom_transformation = st.text_input(
        "Add custom transformation breakdown",
        placeholder="Type and press Enter",
        key="data_editor_custom_transformation_breakdown_input"
    )

    if "custom_transformations" not in state:
        state["custom_transformations"] = []
    if custom_transformation and custom_transformation not in state["custom_transformations"]:
        log.info(
            "[Data Card Editor] Adding custom transformation breakdown: %s",
            custom_transformation
        )
        card_transformations["breakdown"][custom_transformation] = (
            make_dictionary_for_custom_transformation()
        )
        state["custom_transformations"].append(custom_transformation)
        st.rerun()

    for transformation in state["custom_transformations"]:
        _render_breakdown_section(
            transformation,
            transformation,
            card_transformations
        )

def show_annotations_labeling_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Annotations & Labeling")
    state["card_json"]["annotations_labeling"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["annotations_labeling"]["display"],
        key="data_editor_annotations_labeling_display_input",
        width='stretch'
    )

    st.info("Fill this section if any human or algorithmic annotation tasks were "
            "performed in the creation of your dataset.")

    card_annotations_labeling = state["card_json"]["annotations_labeling"]

    # --- Workforce Type ---
    with st.expander("Annotation Workforce Type", expanded=True):
        if "workforce_type_options" not in state:
            state["workforce_type_options"] = [
                "Annotation Target in Data", "Machine-Generated Annotations",
                "Human Annotations (Expert)", "Human Annotations (Non-Expert)",
                "Human Annotations (Employees)", "Human Annotations (Contractors)",
                "Human Annotations (Crowdsourcing)", "Human Annotations (Outsourced / Managed)",
                "Teams", "Unlabeled"
            ]
        for v in card_annotations_labeling["workforce_types"]:
            if v not in state["workforce_type_options"]:
                state["workforce_type_options"].append(v)

        card_annotations_labeling["workforce_types"] = st.multiselect(
            "Select **all applicable** annotation workforce types or methods used",
            options=state["workforce_type_options"],
            default=card_annotations_labeling["workforce_types"],
            key="data_editor_annot_workforce_types"
        )
        custom = st.text_input(
            "Add custom workforce type",
            placeholder="Type and press Enter",
            key="data_editor_custom_workforce_type_input"
        )
        if custom and custom not in state["workforce_type_options"]:
            log.info("[Data Card Editor] Adding custom workforce type: %s", custom)
            state["workforce_type_options"].append(custom)
            st.rerun()

    # --- Annotation Characteristics ---
    with st.expander("Annotation Characteristic(s)", expanded=True):
        st.markdown("Describe relevant characteristics of annotations "
                    "as indicated. For quality metrics, consider "
                    "including accuracy, consensus accuracy, IRR, "
                    "XRR at the appropriate granularity (e.g. across "
                    "dataset, by annotator, by annotation, etc.).")
        entries = card_annotations_labeling["characteristics"]
        to_remove = None
        for i, entry in enumerate(entries):
            with st.container(border=True):
                st.markdown(f"**Entry {i + 1}**")
                entry["annotation_type"] = st.text_input(
                    "Annotation Type", value=entry["annotation_type"], key=f"annot_char_type_{i}"
                )
                entry["table"] = st.data_editor(
                    pd.DataFrame(entry["table"]),
                    column_config={
                        "metric": st.column_config.TextColumn("Annotation Type"),
                        "number": st.column_config.NumberColumn("Number"),
                    },
                    hide_index=True,
                    width='stretch',
                    num_rows="dynamic",
                    key=f"annot_char_table_{i}"
                ).to_dict(orient="records")
                show_caption(entry, "Caption for the table above", f"annot_char_caption_{i}")
                show_notes(entry, "Additional notes", f"annot_char_notes_{i}")
                if st.button("Remove Entry", key=f"annot_char_remove_{i}"):
                    to_remove = i
        if to_remove is not None:
            entries.pop(to_remove)
            st.rerun()
        if st.button("+ Add Characteristic Entry", key="data_editor_annot_char_add"):
            entries.append({
                "annotation_type": "",
                "table": [
                    {"metric": "Number of unique annotations", "number": None},
                    {"metric": "Total number of annotations", "number": None},
                    {"metric": "Average annotations per example", "number": None},
                    {"metric": "Number of annotators per example", "number": None},
                ],
                "caption": "", "notes": ""
            })
            st.rerun()

    # --- Annotation Descriptions ---
    with st.expander("Annotation Description(s)", expanded=True):
        st.markdown("Provide descriptions of the annotations "
                    "applied to the dataset. Include links "
                    "and indicate platforms, tools or libraries "
                    "used wherever possible.")

        entries = card_annotations_labeling["descriptions"]
        to_remove = None
        for i, entry in enumerate(entries):
            with st.container(border=True):
                st.markdown(f"**Entry {i + 1}**")
                entry["annotation_type"] = st.text_input(
                    "Annotation Type",
                    value=entry["annotation_type"],
                    key=f"annot_desc_type_{i}"
                )
                entry["description"] = st.text_area(
                    "Description",
                    value=entry["description"],
                    key=f"annot_desc_desc_{i}"
                )
                entry["link"] = st.text_input(
                    "Link",
                    value=entry["link"],
                    key=f"annot_desc_link_{i}"
                )
                st.markdown("*Platforms, tools, or libraries*")
                plat_to_remove = None
                for j, platform in enumerate(entry["platforms"]):
                    c1, c2, c3 = st.columns([2, 3, 1])
                    platform["name"] = c1.text_input(
                        "Name",
                        value=platform["name"],
                        key=f"annot_desc_plat_name_{i}_{j}"
                    )
                    platform["description"] = c2.text_input(
                        "Description",
                        value=platform["description"],
                        key=f"annot_desc_plat_desc_{i}_{j}"
                    )
                    if c3.button("Remove", key=f"annot_desc_plat_remove_{i}_{j}"):
                        plat_to_remove = j
                if plat_to_remove is not None:
                    entry["platforms"].pop(plat_to_remove)
                    st.rerun()
                if st.button("+ Add Platform", key=f"annot_desc_plat_add_{i}"):
                    entry["platforms"].append({"name": "", "description": ""})
                    st.rerun()
                show_notes(entry, "Additional notes", f"annot_desc_notes_{i}")
                if st.button("Remove Entry", key=f"annot_desc_remove_{i}"):
                    to_remove = i
        if to_remove is not None:
            entries.pop(to_remove)
            st.rerun()
        if st.button("+ Add Description Entry", key="data_editor_annot_desc_add"):
            entries.append(
                {
                    "annotation_type": "",
                    "description": "",
                    "link": "",
                    "platforms": [],
                    "notes": ""
                }
            )
            st.rerun()

    # --- Annotation Distributions ---
    with st.expander("Annotation Distribution(s)", expanded=True):
        st.markdown("Provide a distribution of annotations for each "
                    "annotation or class of annotations using the "
                    "format below.")

        entries = card_annotations_labeling["distributions"]
        to_remove = None
        for i, entry in enumerate(entries):
            with st.container(border=True):
                st.markdown(f"**Entry {i + 1}**")
                st.markdown("**Annotation**")
                entry["annotation_type"] = st.text_input(
                    "Validation Type",
                    value=entry["annotation_type"],
                    key=f"annot_dist_{i}_validation_type"
                )

                st.markdown("**Annotation Distribution**")

                for i, item in enumerate(entry["items"]):
                    col1, col2, col3, col4 = st.columns([0.3, 0.3, 0.3, 0.1])
                    with col1:
                        item["annotations"] = st.text_input(
                            "Annotations (or Class)",
                            value=item["annotations"],
                            key=f"annot_dist_{i}_item_name_{i}"
                        )
                    with col2:
                        item["number"] = st.number_input(
                            "Number",
                            min_value=0,
                            value=item["number"] if item["number"] is not None else 0,
                            key=f"annot_dist_{i}_item_number_{i}"
                        )
                    with col3:
                        item["percentage"] = st.number_input(
                            "Percentage (%)",
                            min_value=0.0,
                            max_value=100.0,
                            value=item["percentage"],
                            key=f"annot_dist_{i}_item_pct_{i}"
                        )
                    with col4:
                        st.write("")
                        st.write("")
                        if st.button("Remove", key=f"annot_dist_{i}_remove_{i}"):
                            entry["items"].pop(i)
                            st.rerun()

                if st.button("+ Add Annotation", key=f"annot_dist_{i}_add"):
                    entry["items"].append({"annotations": "", "number": 0, "percentage": 0.0})
                    st.rerun()

                show_caption(
                    entry,
                    "Caption for the annotation distribution table (optional)",
                    f"annot_dist_{i}_caption_input"
                )
                show_notes(
                    entry,
                    ("Use additional notes to capture any other relevant "
                    "information or considerations about the annotation distribution."),
                    f"annot_dist_{i}_notes_input"
                )
                if st.button("Remove Entry", key=f"annot_dist_remove_{i}"):
                    to_remove = i
        if to_remove is not None:
            entries.pop(to_remove)
            st.rerun()
        if st.button("+ Add Distribution Entry", key="data_editor_annot_dist_add"):
            entries.append(
                {
                    "annotation_type": "",
                    "items": [{"annotations": "", "number": 0, "percentage": 0.0}],
                    "caption": "",
                    "notes": ""
                }
            )
            st.rerun()

    # --- Annotation Tasks ---
    with st.expander("Annotation Task(s)", expanded=True):
        st.markdown("Summarize each task type associated "
                    "with annotations in the dataset.")

        entries = card_annotations_labeling["tasks"]
        to_remove = None
        for i, entry in enumerate(entries):
            with st.container(border=True):
                st.markdown(f"**Entry {i + 1}**")
                _render_annotation_task(entry, f"annot_task_{i}")
                if st.button("Remove Entry", key=f"annot_task_remove_{i}"):
                    to_remove = i
        if to_remove is not None:
            entries.pop(to_remove)
            st.rerun()
        if st.button("+ Add Task Entry", key="data_editor_annot_task_add"):
            entries.append(
                {
                    "task_type": "",
                    "description": "",
                    "instructions": "",
                    "methods": "",
                    "adjudication_policy": "",
                    "golden_questions": "",
                    "notes": ""
                }
            )
            st.rerun()

    # --- Human Annotators ---
    st.markdown("#### Human Annotators")

    st.info("Fill this section if human annotators were used.")

    # Annotator Descriptions
    with st.expander("Annotator Description(s)", expanded=True):
        st.markdown("Provide a brief description for each annotator "
                    "pool performing the human annotation task.")

        entries = card_annotations_labeling["human_annotators"]["descriptions"]
        to_remove = None
        for i, entry in enumerate(entries):
            with st.container(border=True):
                st.markdown(f"**Entry {i + 1}**")
                entry["annotation_type"] = st.text_input(
                    "Annotation Type",
                    value=entry["annotation_type"],
                    key=f"annot_hd_type_{i}"
                )
                entry["task_type"] = st.text_input(
                    "Task type",
                    value=entry["task_type"],
                    key=f"annot_hd_task_{i}"
                )
                entry["num_annotators"] = st.text_input(
                    "Number of unique annotators",
                    value=entry["num_annotators"],
                    key=f"annot_hd_num_{i}"
                )
                entry["expertise"] = st.text_input(
                    "Expertise of annotators",
                    value=entry["expertise"],
                    key=f"annot_hd_expertise_{i}"
                )
                entry["description"] = st.text_area(
                    "Description of annotators",
                    value=entry["description"],
                    key=f"annot_hd_desc_{i}"
                )
                entry["language_distribution"] = st.text_input(
                    "Language distribution",
                    value=entry["language_distribution"],
                    key=f"annot_hd_lang_{i}"
                )
                entry["geographic_distribution"] = st.text_input(
                    "Geographic distribution",
                    value=entry["geographic_distribution"],
                    key=f"annot_hd_geo_{i}"
                )
                entry["annotation_instructions"] = st.text_area(
                    "Summary of annotation instructions",
                    value=entry["annotation_instructions"],
                    key=f"annot_hd_instr_{i}"
                )
                entry["gold_questions"] = st.text_area(
                    "Summary of gold questions",
                    value=entry["gold_questions"],
                    key=f"annot_hd_gold_{i}"
                )
                entry["platforms"] = st.text_input(
                    "Annotation platforms",
                    value=entry["platforms"],
                    key=f"annot_hd_plat_{i}"
                )
                show_notes(entry, "Additional notes", f"annot_hd_notes_{i}")
                if st.button("Remove Entry", key=f"annot_hd_remove_{i}"):
                    to_remove = i
        if to_remove is not None:
            entries.pop(to_remove)
            st.rerun()
        if st.button("+ Add Annotator Description", key="data_editor_annot_hd_add"):
            entries.append(
                {
                    "annotation_type": "",
                    "task_type": "",
                    "num_annotators": "",
                    "expertise": "",
                    "description": "",
                    "language_distribution": "",
                    "geographic_distribution": "",
                    "annotation_instructions": "",
                    "gold_questions": "",
                    "platforms": "",
                    "notes": ""
                }
            )
            st.rerun()

    # Annotator Tasks
    with st.expander("Annotator Task(s)", expanded=True):
        st.markdown("Provide a brief description for each "
                    "annotator pool performing the human "
                    "annotation task.")

        entries = card_annotations_labeling["human_annotators"]["tasks"]
        to_remove = None
        for i, entry in enumerate(entries):
            with st.container(border=True):
                st.markdown(f"**Entry {i + 1}**")
                _render_annotation_task(entry, f"annot_htask_{i}")
                if st.button("Remove Entry", key=f"annot_htask_remove_{i}"):
                    to_remove = i
        if to_remove is not None:
            entries.pop(to_remove)
            st.rerun()
        if st.button("+ Add Task Entry", key="data_editor_annot_htask_add"):
            entries.append(
                {
                    "task_type": "",
                    "description": "",
                    "instructions": "",
                    "methods": "",
                    "adjudication_policy": "",
                    "golden_questions": "",
                    "notes": ""
                }
            )
            st.rerun()

    # Languages, Locations, Genders - using your existing _show_distribution_section
    for label, field in [
        ("Language", "languages"),
        ("Location", "locations"),
        ("Gender", "genders")
    ]:
        with st.expander(f"{label}(s)", expanded=True):
            entries = card_annotations_labeling["human_annotators"][field]
            to_remove = None
            for i, entry in enumerate(entries):
                st.markdown(f"**Entry {i + 1}**")
                _show_distribution_section(label, f"annot_{field}_{i}", entry)
                if st.button("Remove Entry", key=f"annot_{field}_remove_{i}"):
                    to_remove = i
            if to_remove is not None:
                entries.pop(to_remove)
                st.rerun()
            if st.button(f"+ Add {label} Entry", key=f"annot_{field}_add"):
                entries.append(
                    {
                        "validation_type": "",
                        "items": [{"name": "", "percentage": 0.0}],
                        "caption": "",
                        "notes": ""
                    }
                )
                st.rerun()

def show_validation_types_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Validation Types")
    state["card_json"]["validation_types"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["validation_types"]["display"],
        key="data_editor_validation_types_display_input",
        width='stretch'
    )

    st.info("Fill this section if the data in the dataset was validated during "
            "or after the creation of your dataset.")

    card_validation_types = state["card_json"]["validation_types"]

    with st.expander("Method(s)", expanded=True):

        if "validation_method_options" not in state:
            state["validation_method_options"] = [
                "Data Type Validation",
                "Range and Constraint Validation",
                "Code/cross-reference Validation",
                "Structured Validation",
                "Consistency Validation",
                "Not Validated"
            ]

        for v in card_validation_types["methods"]:
            if v not in state["validation_method_options"]:
                state["validation_method_options"].append(v)

        card_validation_types["methods"] = st.multiselect(
            "Select **all applicable**:",
            options=state["validation_method_options"],
            default=card_validation_types["methods"],
            key="data_editor_validation_methods_input"
        )

        custom = st.text_input(
            "Add custom validation method",
            placeholder="Type and press Enter",
            key="data_editor_custom_validation_method_input"
        )
        if custom and custom not in state["validation_method_options"]:
            log.info("[Data Card Editor] Adding custom validation method: %s", custom)
            state["validation_method_options"].append(custom)
            st.rerun()

    with st.expander("Breakdown(s)", expanded=True):

        with st.container(border=True):
            st.markdown("Provide a description of the fields and data points that were validated.")

            for i, breakdown in enumerate(card_validation_types["breakdowns"]):
                breakdown["validation_type"] = st.text_input(
                    f"Validation Type for Breakdown {i+1}",
                    value=breakdown["validation_type"],
                    key=f"validation_breakdown_type_{i}"
                )
                breakdown["n_data_points_validated"] = st.text_input(
                    f"Number of Data Points Validated for Breakdown {i+1}",
                    value=breakdown["n_data_points_validated"],
                    key=f"validation_breakdown_n_data_points_{i}"
                )
                for j, field in enumerate(breakdown["fields_validated"]):
                    col1, col2, col3 = st.columns([0.4, 0.4, 0.2])
                    with col1:
                        field["field"] = st.text_input(
                            f"Field {j+1} Validated for Breakdown {i+1}",
                            value=field["field"],
                            key=f"validation_breakdown_{i}_field_{j}"
                        )
                    with col2:
                        field["count"] = st.text_input(
                            f"Number of Data Points with Field {j+1} Validated for Breakdown {i+1}",
                            value=field["count"],
                            key=f"validation_breakdown_{i}_field_{j}_count"
                        )
                    with col3:
                        st.write("")
                        st.write("")
                        if st.button(
                            "Remove",
                            key=f"validation_breakdown_{i}_field_remove_{j}"
                        ):
                            log.info(
                                "[Data Card Editor] Removing validated field: %s from breakdown: %s",
                                field, breakdown
                            )
                            breakdown["fields_validated"].pop(j)
                            st.rerun()
                if st.button(
                    f"+ Add Validated Field for Breakdown {i+1}",
                    key=f"validation_breakdown_{i}_field_add"
                ):
                    breakdown["fields_validated"].append({"field": "", "count": ""})
                    st.rerun()
                if st.button("Remove", key=f"validation_breakdown_remove_{i}"):
                    log.info(
                        "[Data Card Editor] Removing validation breakdown: %s",
                        breakdown
                    )
                    card_validation_types["breakdowns"].pop(i)
                    st.rerun()
                show_caption(
                    breakdown,
                    ("Use additional notes to capture any other"
                    "relevant information or considerations."),
                    key=f"validation_breakdown_{i}_notes"
                )
            if st.button("+ Add Validation Breakdown", key="data_editor_validation_breakdown_add"):
                card_validation_types["breakdowns"].append(
                    {"validation_type": "", "n_data_points_validated": "",
                     "fields_validated": [], "caption": "" }
                )
                st.rerun()

    with st.expander("Description(s)", expanded=True):

        with st.container(border=True):
            st.markdown("Provide a description of the methods used to validate the dataset.")
            for i, description in enumerate(card_validation_types["description"]):
                st.markdown(f"Validation Description {i+1}")
                description["validation_type"] = st.text_input(
                    f"Validation Type for Description {i+1}",
                    value=description["validation_type"],
                    key=f"validation_description_type_{i}"
                )
                description["method"] = st.text_area(
                    f"Method Description for Description {i+1}",
                    value=description["method"],
                    key=f"validation_description_method_{i}"
                )
                for j, platform in enumerate(description["platforms"]):
                    col1, col2 = st.columns([0.8, 0.2])
                    with col1:
                        description["platforms"][i] = st.text_input(
                            f"Platform {j+1} Used for Description {i+1}",
                            value=platform,
                            key=f"validation_description_{i}_platform_{j}"
                        )
                    with col2:
                        if st.button(
                            "Remove",
                            key=f"validation_description_{i}_platform_remove_{j}"
                        ):
                            log.info(
                                "[Data Card Editor] Removing validation description platform: %s from description: %s",
                                platform, description
                            )
                            description["platforms"].pop(j)
                            st.rerun()
                if st.button(
                    f"+ Add Platform for Description {i+1}",
                    key=f"validation_description_{i}_platform_add"
                ):
                    description["platforms"].append("")
                    st.rerun()
                description["validation_results"] = st.text_area(
                    f"Validation Results for Description {i+1}",
                    value=description["validation_results"],
                    key=f"validation_description_results_{i}"
                )
                show_notes(
                    description,
                    ("Use additional notes to capture any other"
                    "relevant information or considerations."),
                    key=f"validation_description_{i}_notes"
                )
                if st.button("Remove Description", key=f"validation_description_remove_{i}"):
                    log.info(
                        "[Data Card Editor] Removing validation description: %s",
                        description
                    )
                    card_validation_types["description"].pop(i)
                    st.rerun()
            if st.button(
                "+ Add Validation Description",
                key="data_editor_validation_description_add"
            ):
                card_validation_types["description"].append(
                    {
                        "validation_type": "",
                        "method": "",
                        "platforms": [],
                        "validation_results": "",
                        "notes": ""
                    }
                )
                st.rerun()

    st.markdown("#### Description of Human Validators")

    card_description_of_human_validators = card_validation_types["description_of_human_validators"]

    st.info("Fill this section if the dataset was validated using human validators")

    with st.expander("Characteristic(s)", expanded=True):

        with st.container(border=True):
            st.markdown("Provide characteristics of the validator pool(s). Use additional "
                        "notes to capture any other relevant information or considerations.")
            for i, characteristics in enumerate(
                card_description_of_human_validators["characteristics"]
            ):
                characteristics["validation_type"] = st.text_input(
                    "Validation Type for Human Validators",
                    value=characteristics["validation_type"],
                    key=f"human_validators_characteristics_validation_type_input_{i}"
                )
                characteristics["unique_validators"] = st.text_input(
                    "Number of Unique Validators",
                    value=characteristics["unique_validators"],
                    key=f"human_validators_characteristics_unique_validators_input_{i}"
                )
                characteristics["n_per_validator"] = st.text_input(
                    "Number of Data Points Validated per Validator",
                    value=characteristics["n_per_validator"],
                    key=f"human_validators_characteristics_n_per_validator_input_{i}"
                )
                characteristics["average_cost"] = st.text_input(
                    "Average cost/task/validator",
                    value=characteristics["average_cost"],
                    key=f"human_validators_characteristics_average_cost_input_{i}"
                )
                characteristics["training_provided"] = st.text_input(
                    "Training provided to human validators (Y/N)",
                    value=characteristics["training_provided"],
                    key=f"human_validators_characteristics_training_provided_input_{i}"
                )
                characteristics["expertise_required"] = st.text_input(
                    "Expertise required of human validators (Y/N)",
                    value=characteristics["expertise_required"],
                    key=f"human_validators_characteristics_expertise_required_input_{i}"
                )
                if st.button(
                    "Remove Characteristic",
                    key=f"human_validators_characteristics_remove_{i}"
                ):
                    log.info(
                        "[Data Card Editor] Removing human validator characteristic: %s",
                        characteristics
                    )
                    card_description_of_human_validators["characteristics"].pop(i)
                    st.rerun()
            if st.button(
                "+ Add Characteristic",
                key="data_editor_human_validators_characteristics_add"
            ):
                card_description_of_human_validators["characteristics"].append(
                    {
                        "validation_type": "",
                        "unique_validators": "",
                        "n_per_validator": "",
                        "average_cost": "",
                        "training_provided": "",
                        "expertise_required": ""
                    }
                )
                st.rerun()


    with st.expander("Description(s)", expanded=True):

        with st.container(border=True):
            st.markdown("Provide a brief description of the validator pool(s). Use additional "
                        "notes to capture any other relevant information or considerations.")

            for i, description in enumerate(card_description_of_human_validators["descriptions"]):
                st.markdown(f"Description {i+1}")
                description["validation_type"] = st.text_input(
                    f"Validation Type for Description {i+1}",
                    value=description["validation_type"],
                    key=f"human_validators_description_validation_type_{i}"
                )
                description["validator_description"] = st.text_area(
                    f"Description of Validator Pool for Description {i+1}",
                    value=description["validator_description"],
                    key=f"human_validators_description_validator_description_{i}"
                )
                description["training_provided"] = st.text_area(
                    f"Training provided to Validators for Description {i+1}",
                    value=description["training_provided"],
                    key=f"human_validators_description_training_provided_{i}"
                )
                description["validator_selection_criteria"] = st.text_area(
                    f"Validator Selection Criteria for Description {i+1}",
                    value=description["validator_selection_criteria"],
                    key=f"human_validators_description_validator_selection_criteria_{i}"
                )
                show_notes(
                    description,
                    ("Use additional notes to capture any other "
                    "relevant information or considerations."),
                    key=f"human_validators_description_{i}_notes"
                )
                if st.button("Remove Description", key=f"human_validators_description_remove_{i}"):
                    log.info(
                        "[Data Card Editor] Removing human validator description: %s",
                        description
                    )
                    card_description_of_human_validators["descriptions"].pop(i)
                    st.rerun()
            if st.button("+ Add Description", key="data_editor_human_validators_description_add"):
                card_description_of_human_validators["descriptions"].append(
                    {
                        "validation_type": "",
                        "validator_description": "",
                        "training_provided": "",
                        "validator_selection_criteria": "",
                        "notes": ""
                    }
                )
                st.rerun()

    _show_distribution_validation_section(
        "Language(s)",
        "lang",
        card_description_of_human_validators["languages"]
    )
    _show_distribution_validation_section(
        "Location(s)",
        "loc",
        card_description_of_human_validators["locations"]
    )
    _show_distribution_validation_section(
        "Gender(s)",
        "gen",
        card_description_of_human_validators["genders"]
    )

def show_sampling_methods_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Sampling Methods")
    state["card_json"]["sampling_methods"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["sampling_methods"]["display"],
        key="data_editor_sampling_methods_display_input",
        width='stretch'
    )

    card_sampling_methods = state["card_json"]["sampling_methods"]

    with st.expander("Method(s) Used", expanded=True):

        if "method_used_options" not in state:
            state["method_used_options"] = [
                "Cluster Sampling",
                "Haphazard Sampling",
                "Multi-stage Sampling",
                "Random Sampling",
                "Retrospective Sampling",
                "Stratified Sampling",
                "Systematic Sampling",
                "Weighted Sampling",
                "Unknown",
                "Unsampled"
            ]

        for m in card_sampling_methods["method_used"]:
            if m not in state["method_used_options"]:
                state["method_used_options"].append(m)

        card_sampling_methods["method_used"] = st.multiselect(
            "Select **all applicable** methods used in the creation of this dataset:",
            options=state["method_used_options"],
            default=card_sampling_methods["method_used"],
            key="data_editor_sampling_methods_methods_used_input"
        )
        custom = st.text_input(
            "Add custom sampling method",
            placeholder="Type and press Enter",
            key="data_editor_custom_sampling_method_input"
        )
        if custom and custom not in state["method_used_options"]:
            log.info("[Data Card Editor] Adding custom sampling method: %s", custom)
            state["method_used_options"].append(custom)
            st.rerun()

    with st.expander("Characteristic(s)", expanded=True):
        st.markdown("Provide characteristics of each sampling method used.")

        for i, method in enumerate(card_sampling_methods["characteristics"]):
            st.markdown(f"Sampling Method {i+1}")
            method["sampling_type"] = st.text_input(
                "Sampling Type",
                value=method["sampling_type"],
                key=f"sampling_method_characteristic_method_{i}"
            )

            df = pd.DataFrame(list(method.items()), columns=["Field", "Value"])

            edited_df = st.data_editor(
                df,
                column_config={
                    "Field": st.column_config.TextColumn(disabled=True),
                    "Value": st.column_config.TextColumn(),
                },
                width="stretch",
                hide_index=True
            )
            card_sampling_methods["characteristics"][i] = dict(
                zip(edited_df["Field"], edited_df["Value"])
            )

            if st.button("Remove", key=f"sampling_method_characteristic_remove_{i}"):
                log.info(
                    "[Data Card Editor] Removing sampling method characteristic: %s",
                    method
                )
                card_sampling_methods["characteristics"].pop(i)
                st.rerun()
        if st.button(
            "+ Add Sampling Method Characteristic",
            key="data_editor_sampling_method_characteristic_add"
        ):
            card_sampling_methods["characteristics"].append(
                {
                    "sampling_type":"",
                    "upstream_source":"",
                    "total_data_sampled":"",
                    "sample_size":"",
                    "threshold_applied":"",
                    "sampling_rate":"",
                    "sample_mean":"",
                    "sample_std":"",
                    "sampling_distribution":"",
                    "sampling_variation":"",
                    "sample_statistic":"",
                    "caption":"",
                    "notes":""
                }
            )
            st.rerun()

    with st.expander("Sampling Criteria", expanded=True):

        st.markdown("Describe the criteria used to sample data from upstream sources.")

        for i, criteria in enumerate(card_sampling_methods["sampling_criteria"]):
            st.markdown(f"Sampling Criteria {i+1}")

            col1, col2 = st.columns([0.2,0.8])

            with col1:
                criteria["sampling_method"] = st.text_input(
                    "Sampling Method",
                    value=criteria["sampling_method"],
                    key=f"sampling_criteria_method_{i}"
                )
            with col2:
                criteria["summary"] = st.text_area(
                    "Summary and notes",
                    value=criteria["summary"],
                    key=f"sampling_criteria_summary_{i}"
                )

            if st.button("Remove", key=f"sampling_criteria_remove_{i}"):
                log.info(
                    "[Data Card Editor] Removing sampling criteria: %s",
                    criteria
                )
                card_sampling_methods["sampling_criteria"].pop(i)
                st.rerun()
        if st.button("+ Add Sampling Criteria", key="data_editor_sampling_criteria_add"):
            card_sampling_methods["sampling_criteria"].append(
                {"sampling_method": "", "summary": ""}
            )
            st.rerun()

def show_known_applications_benchmarks_tab(state):
    col1, col2 = st.columns([0.8,0.2])
    col1.markdown("### Known Applications & Benchmarks")
    state["card_json"]["known_applications_benchmarks"]["display"] = col2.checkbox(
        "Include in data card?",
        value=state["card_json"]["known_applications_benchmarks"]["display"],
        key="data_editor_known_applications_benchmarks_display_input",
        width='stretch'
    )
    st.info("Fill out the following section if your dataset was primarily "
             "created for use in AI or ML system(s)")

    card_known_applications_benchmarks = state["card_json"]["known_applications_benchmarks"]

    with st.expander("ML Application(s)", expanded=True):

        ml_applications = st.text_area(
            "Provide a list of key ML tasks that the dataset has been used for.",
            value=";".join(
                card_known_applications_benchmarks["ml_applications"]
            ),
            key="data_editor_ml_applications_input"
        )

        card_known_applications_benchmarks["ml_applications"] = (
            ml_applications.replace(" ","").split(";") if ml_applications else []
        )

    with st.expander("Evaluation Result(s)", expanded=True):

        st.markdown("Provide the evaluation results from models that "
                    "this dataset has been used in.")

        for i, result in enumerate(card_known_applications_benchmarks["evaluation_results"]):
            st.markdown(f"Model {i+1}")
            col1, col2, col3 = st.columns([0.2,0.3,0.5])
            with col1:
                result["model_name"] = st.text_input(
                    "Model Name",
                    value=result["model_name"],
                    key=f"evaluation_result_model_name_{i}"
                )
            with col2:
                result["model_card_link"] = st.text_area(
                    "Model Card link",
                    value=result["model_card_link"],
                    key=f"evaluation_result_model_card_link_{i}"
                )
            with col3:
                result["evaluation_results"] = st.text_area(
                    "Evaluation Results - Summarize here. Include links as appropriate.",
                    value=result["evaluation_results"],
                    key=f"evaluation_result_evaluation_results_{i}"
                )

            col1, col2 = st.columns([0.5, 0.5])
            with col1:
                show_caption(
                    result,
                    "Caption for the evaluation result (optional)",
                    key=f"evaluation_result_caption_{i}"
                )
            with col2:
                show_notes(
                    result,
                    ("Use additional notes to capture any other relevant "
                    "information or considerations."),
                    key=f"evaluation_results_notes_{i}"
                )

            if st.button("Remove", key=f"evaluation_result_remove_{i}"):
                log.info(
                    "[Data Card Editor] Removing evaluation result: %s",
                    result
                )
                card_known_applications_benchmarks["evaluation_results"].pop(i)
                st.rerun()

        if st.button("+ Add Evaluation Result", key="data_editor_evaluation_result_add"):
            card_known_applications_benchmarks["evaluation_results"].append(
                {
                    "model_name":"",
                    "model_card_link":"",
                    "evaluation_results":"",
                    "caption":"",
                    "notes":""
                }
            )
            st.rerun()

    with st.expander("Evaluation Process(es)", expanded=True):

        st.markdown("Provide a description of the evaluation process for "
                    "the model's overall performance or the determination "
                    "of how the dataset contributes to the model's performance.")

        for i, process in enumerate(card_known_applications_benchmarks["evaluation_processes"]):
            st.markdown(f"Model & Method {i+1}")

            col1, col2 = st.columns([0.2,0.8])
            with col1:
                process["model_name"] = st.text_input(
                    "Model Name",
                    value=process["model_name"],
                    key=f"evaluation_process_model_name_{i}"
                )
            with col2:
                process["method_used"] = st.text_area(
                    "Method Used - Summarize here. Include links as appropriate.",
                    value=process["method_used"],
                    key=f"evaluation_process_method_used_{i}"
                )

            process["process"] = st.text_area(
                "Process - Summarize here. Include links as appropriate.",
                value=process["process"],
                key=f"evaluation_process_process_{i}"
            )
            process["factors"] = st.text_area(
                "Factors - Summarize here. Include links as appropriate.",
                value=process["factors"],
                key=f"evaluation_process_factors_{i}"
            )
            process["considerations"] = st.text_area(
                "Considerations - Summarize here. Include links as appropriate.",
                value=process["considerations"],
                key=f"evaluation_process_considerations_{i}"
            )
            process["results"] = st.text_area(
                "Results - Summarize here. Include links as appropriate.",
                value=process["results"],
                key=f"evaluation_process_results_{i}"
            )
            show_notes(
                process,
                ("Use additional notes to capture any other relevant"
                "information or considerations."),
                key=f"evaluation_process_notes_{i}"
            )

            if st.button("Remove", key=f"evaluation_process_remove_{i}"):
                log.info(
                    "[Data Card Editor] Removing evaluation process: %s",
                    process
                )
                card_known_applications_benchmarks["evaluation_processes"].pop(i)
                st.rerun()
        if st.button("+ Add Evaluation Process", key="data_editor_evaluation_process_add"):
            card_known_applications_benchmarks["evaluation_processes"].append(
                {
                    "model_name":"",
                    "method_used":"",
                    "process":"",
                    "factors":"",
                    "considerations":"",
                    "results":"",
                    "notes":""
                }
            )
            st.rerun()

    with st.expander("Description(s) and Statistic(s)", expanded=True):

        st.markdown("Provide a description of the model(s) and task(s) "
                    "that this dataset has been used in.")

        for i, description in enumerate(
            card_known_applications_benchmarks["descriptions_and_statistics"]
        ):
            st.markdown(f"Model {i+1}")

            col1, col2, col3 = st.columns([0.2,0.2,0.6])

            with col1:
                description["model_name"] = st.text_input(
                    "Model Name",
                    value=description["model_name"],
                    key=f"description_model_name_{i}"
                )
            with col2:
                description["model_card_link"] = st.text_area(
                    "Model Card link",
                    value=description["model_card_link"],
                    key=f"description_model_card_link_{i}"
                )
            with col3:
                description["model_description"] = st.text_area(
                    "Model Description - Summarize here. Include links as appropriate.",
                    value=description["model_description"],
                    key=f"description_model_description_{i}"
                )
            show_notes(
                description,
                ("Use additional notes to capture any other relevant information or "
                "considerations."),
                key=f"description_notes_{i}"
            )

            if st.button("Remove", key=f"description_remove_{i}"):
                log.info(
                    "[Data Card Editor] Removing description and statistic: %s",
                    description
                )
                card_known_applications_benchmarks["descriptions_and_statistics"].pop(i)
                st.rerun()
        if st.button("+ Add Description and Statistic", key="data_editor_description_add"):
            card_known_applications_benchmarks["descriptions_and_statistics"].append(
                {
                    "model_name":"",
                    "model_card_link":"",
                    "model_description":"",
                    "notes":""
                }
            )
            st.rerun()

    with st.expander("Expected Performance and Known Caveats", expanded=True):

        st.markdown("Provide a description of the expected performance "
                    "and known caveats of the models for this dataset.")

        for i, performance in enumerate(
            card_known_applications_benchmarks["expected_performance_and_caveats"]
        ):
            st.markdown(f"Model {i+1}")

            col1, col2, col3 = st.columns([0.2,0.4,0.4])
            with col1:
                performance["model_name"] = st.text_input(
                    "Model Name",
                    value=performance["model_name"],
                    key=f"performance_model_name_{i}"
                )
            with col2:
                performance["excepected_performance"] = st.text_area(
                    "Expected Performance - Summarize here. Include links as appropriate.",
                    value=performance["excepected_performance"],
                    key=f"performance_excepected_performance_{i}"
                )
            with col3:
                performance["known_caveats"] = st.text_area(
                    "Known Caveats - Summarize here. Include links as appropriate.",
                    # diagrams, visualizations, and tables as relevant.
                    value=performance["known_caveats"],
                    key=f"performance_known_caveats_{i}"
                )
            show_notes(
                performance,
                ("Use additional notes to capture any other relevant information or "
                "considerations."),
                key=f"performance_notes_{i}"
            )
            if st.button("Remove", key=f"performance_remove_{i}"):
                log.info(
                    "[Data Card Editor] Removing expected performance and known caveats: %s",
                    performance
                )
                card_known_applications_benchmarks["expected_performance_and_caveats"].pop(i)
                st.rerun()
        if st.button(
            "+ Add Expected Performance and Known Caveats",
            key="data_editor_performance_add"
        ):
            card_known_applications_benchmarks["expected_performance_and_caveats"].append(
                {
                    "model_name":"",
                    "excepected_performance":"",
                    "known_caveats":"",
                    "notes":""
                }
            )
            st.rerun()

def show_terms_of_art_tab(state):
    st.markdown("### Terms of Art")

    st.markdown("Use this space to include the expansions and definitions of any "
                "acronyms, concepts, or terms of art used across the Data Card.")
    st.markdown("Use standard definitions where possible. Include the source of the definition "
                "where indicated. If you are using an interpretation, "
                "adaptation, or modification of the standard definition for the purposes of your "
                "Data Card or dataset, include your interpretation as well")

    terms = state["card_json"]["terms_of_art"]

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

    if st.button("+ Add term of art", key="data_editor_term_add"):
        log.info("[Data Card Editor] Adding a term of art")
        terms.append({"term": "", "definition": "", "source": "", "interpretation": ""})
        st.rerun()

def show_reflections_on_data_tab(state):

    st.markdown("### Reflections on Data")

    st.markdown("Use this space to include any additional information about the "
                "dataset that has not been captured by the Data Card.")

    reflections = state["card_json"]["reflections_on_data"]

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

    if st.button("+ Add reflection", key="data_editor_reflection_add"):
        log.info("[Data Card Editor] Adding a reflection")
        reflections.append({"title": "", "notes": ""})
        st.rerun()

def show_data_card_editor(state):
    """
    Displays the data card editor interface in the Streamlit app.

    Args:
        state (dict): The current node state.
    """
    if st.session_state.pop("agent_dialog_just_closed", False):
        st.rerun()
    col1, col2 = st.columns([0.8,0.2])
    with col1:
        st.title("Data Card Editor")
    with col2:
        st.write("")
        st.write("")
        st.button(
            "Card Filler Agent",
            on_click=card_filler_agent_dialog,
            kwargs={"state": state},
            key="card_filler_agent_button"
        )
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
        show_summary_tab(state)
    with authorship_tab:
        show_authorship_tab(state)
    with dataset_overview_tab:
        show_dataset_overview_tab(state)
    with example_of_data_points_tab:
        show_example_of_data_points_tab(state)
    with motivations_intentions_tab:
        show_motivations_intentions_tab(state)
    with access_retention_wipeout_tab:
        show_access_retention_wipeout_tab(state)
    with provenance_tab:
        show_provenance_tab(state)
    with human_and_other_sensitive_attributes_tab:
        show_human_and_other_sensitive_attributes_tab(state)
    with extended_use_tab:
        show_extended_use_tab(state)
    with transformations_tab:
        show_transformations_tab(state)
    with annotations_labeling_tab:
        show_annotations_labeling_tab(state)
    with validation_types_tab:
        show_validation_types_tab(state)
    with sampling_methods_tab:
        show_sampling_methods_tab(state)
    with known_applications_benchmarks_tab:
        show_known_applications_benchmarks_tab(state)
    with terms_of_art_tab:
        show_terms_of_art_tab(state)
    with reflections_on_data_tab:
        show_reflections_on_data_tab(state)
