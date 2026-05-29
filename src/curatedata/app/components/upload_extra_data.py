import streamlit as st
import pandas as pd
from typeguard import typechecked

from src.curatedata.utils.load_data import load_dataset
from src.curatedata.utils.helpers import sort_patterns_by_occurrence
from src.curatedata.llm.search_patterns import search_patterns_in_dataset

from helpers import handle_dataset_change
from components.patterns import get_patterns_html

@typechecked
def _format_context_checking(context_checking_results: list[dict]) -> None:
    sorted_items = sort_patterns_by_occurrence(context_checking_results)

    found = [item for item in sorted_items if item["matching_rows"]]
    not_found = [item for item in sorted_items if not item["matching_rows"]]

    counter = 0
    for group_title, group in [("Found Patterns", found), ("Not Found Patterns", not_found)]:
        if not group:
            continue

        st.markdown(f"### {group_title}")

        for pattern in group:
            with st.expander(pattern["description"], expanded=True):

                html_col, btn_col2 = st.columns([0.9, 0.1])
                with btn_col2:
                    if st.button(
                        "✖ Remove",
                        key=f"remove_aditional_data_{counter}",
                        help="Remove samples matching this pattern",
                        disabled=not pattern["matching_rows"],
                        width="stretch"
                    ):
                        st.session_state[f"remove_{counter}"] = True
                        pass
                with html_col:
                    st.markdown(
                        get_patterns_html(pattern, after_search=True),
                        unsafe_allow_html=True
                    )

            if st.session_state.get(f"remove_{counter}", False):
                col1, col2 = st.columns(2)
                with col1:
                    if st.button(
                        "Yes, remove samples",
                        type="primary",
                        width="stretch",
                        key=f"confirm_remove_{counter}"
                    ):
                        mask = pd.Series(True, index=st.session_state.new_df.index)
                        eps = 1e-6

                        for feature_name, feature_values in pattern["features"].items():
                            if feature_values is None:
                                mask &= st.session_state.new_df[feature_name].isna()
                            elif isinstance(feature_values, list):
                                mask &= st.session_state.new_df[feature_name].astype(str).isin(
                                    [str(v) for v in feature_values]
                                )
                            elif isinstance(feature_values, dict) \
                                and "min" in feature_values and "max" in feature_values:
                                mask = mask & (
                                        (st.session_state.new_df[feature_name] >= feature_values["min"] - eps) &
                                        (st.session_state.new_df[feature_name] <= feature_values["max"] + eps)
                                    )
                            else:
                                mask &= st.session_state.new_df[feature_name].astype(str) == str(feature_values)
                            mask &= mask.fillna(False)
                        st.session_state.new_df.drop(
                            index=st.session_state.new_df[mask].index,
                            inplace=True
                        )
                        st.session_state.pop(f"remove_{counter}", None)
                with col2:
                    if st.button(
                        "No, keep samples",
                        type="secondary",
                        width="stretch",
                        key=f"cancel_remove_{counter}"
                    ):
                        st.session_state.pop(f"remove_{counter}", None)
            counter+=1

@typechecked
def find_samples_in_patterns(patterns: list[dict], df: pd.DataFrame) -> tuple[int, int]:
    samples_in_patterns = 0
    samples_not_in_patterns = len(df)

    for pattern in patterns:
        mask = pd.Series(True, index=df.index)
        eps = 1e-6

        for feature_name, feature_values in pattern["features"].items():
            if feature_values is None:
                mask &= df[feature_name].isna()
            elif isinstance(feature_values, list):
                mask &= df[feature_name].astype(str).isin([str(v) for v in feature_values])
            elif isinstance(feature_values, dict) \
                and "min" in feature_values and "max" in feature_values:
                mask = mask & (
                        (df[feature_name] >= feature_values["min"] - eps) &
                        (df[feature_name] <= feature_values["max"] + eps)
                    )
            else:
                mask &= df[feature_name].astype(str) == str(feature_values)
            mask &= mask.fillna(False)
        samples_in_pattern = mask.sum()
        samples_in_patterns += samples_in_pattern
        samples_not_in_patterns -= samples_in_pattern
    return int(samples_in_patterns), int(samples_not_in_patterns)

@st.dialog("📂 Upload Additional Data", width="large")
def upload_extra_data(reg_node_id, node, log):
    st.markdown("#### Upload Additional Dataset")

    uploaded = st.file_uploader(
        "Upload Data",
        type=["csv", "json", "jsonl", "dta", "tsv", "xlsx", "xls",
        "parquet", "hdf", "h5", "sas7bdat", "xpt", "pkl", "pickle"],
        key=f"data_uploader_{reg_node_id}_{node.id}",
    )

    if uploaded:
        log.info(
            "[Uploading] Data uploaded for node %s: %s.",
            st.session_state.selected_node,
            uploaded.name
        )
        if "new_df" not in st.session_state:
            st.session_state.new_df = load_dataset(uploaded)

        st.markdown("**Data overview:**")

        samples_in_patterns, samples_not_in_patterns = find_samples_in_patterns(
            node.state["llm_patterns"]["patterns"],
            st.session_state.new_df
        )

        data_overview = {
            "Metrics": ["Features", "Samples", "Missing Cells", "Missing Cells (%)",
                        "Duplicate Samples", "Duplicate Samples (%)", "Samples in patterns",
                         "Samples not in patterns"],
            "Values": [st.session_state.new_df.shape[1], st.session_state.new_df.shape[0],
                       st.session_state.new_df.isna().sum().sum(),
                       round(st.session_state.new_df.isna().mean().mean() * 100, 2),
                       st.session_state.new_df.duplicated().sum(),
                       round(st.session_state.new_df.duplicated().mean() * 100, 2),
                       samples_in_patterns,samples_not_in_patterns]
        }

        st.dataframe(data_overview, hide_index=True)


        st.markdown("**Pattern distribution of the new dataset:**")

        st.session_state.new_context_report = search_patterns_in_dataset(
            node.state["llm_patterns"]["patterns"],
            st.session_state.new_df
        )

        _format_context_checking(
            context_checking_results=st.session_state.new_context_report
        )

        col1, col2 = st.columns(2)

        if col1.button("Add data to existing dataset", type="primary", width="stretch"):
            node.state["dataset"] = pd.concat(
                [node.state["dataset"], st.session_state.new_df],
                ignore_index=True
            )
            node.state["logger"].set_active_dataset(
                uploaded.getvalue(),
                node.state["card_json"]["summary"]["dataset_name"]
            )
            node.state["logger"].save_dataset_version(
                    df = node.state["dataset"],
                    label = "Version with additional data"
                )
            st.session_state.pop("new_df", None)
            st.session_state.pop("new_context_report", None)
            st.session_state.pending_toast.append(
                {
                    "text": "Data added to existing dataset.",
                    "icon": "✅"
                }
            )
            handle_dataset_change(
                state=node.state,
                reset_report=True,
                dataset_changed=True
            )
        elif col2.button("Cancel", type="secondary", width="stretch"):
            st.session_state.pop("new_df", None)
            st.session_state.pop("new_context_report", None)
            st.rerun()
