"""
Module for the visualisation of the profiling component.
"""
import streamlit as st
import re
import matplotlib.pyplot as plt
import logging
import copy
import pandas as pd
from typeguard import typechecked

from src.curatedata.app.core.local_node.profiling import (
                            get_overview, create_correlation_heatmap, generate_context_patterns,
                            find_undetected_patterns, get_numeric_feature_stats,
                            get_categorical_feature_stats, create_feature_histogram,
                            create_interactions_plot, generate_missing_data_figure,
                            get_automatic_problems)
from src.curatedata.app.components.create_samples_modal import create_samples_modal
from src.curatedata.app.components.patterns import get_patterns_html
from src.curatedata.llm.search_patterns import search_patterns_in_dataset
from src.curatedata.llm.prompt_problems import get_data_problems
from src.curatedata.utils.helpers import (get_numeric_features, load_config,
                                          sort_patterns_by_occurrence)
from src.curatedata.plotting.patterns import plot_pattern_ranges
from src.curatedata.app.helpers import handle_dataset_change, missing_pattern_modal
from src.curatedata.llm.prompt_context import get_context_patterns

log = logging.getLogger("streamlit_app")
config = load_config()

@typechecked
def _send_patterns_to_central_node(state, node):
    if node is not None and "patterns" in state:
        node.send_patterns_to_central_node()

@st.dialog("Create Pattern", width='medium')
def _create_pattern_modal(state, patterns:list):
    if "pattern_to_add" not in st.session_state:
        st.session_state.pattern_to_add = {
            "description": "",
            "occurrence": "FREQUENT",
            "features": {}
        }
    st.session_state.pattern_to_add["description"] = st.text_area(
        "Pattern Description",
        value=st.session_state.pattern_to_add["description"],
        key="pattern_desc"
    )

    st.session_state.pattern_to_add["occurrence"] = st.selectbox(
        "Pattern Occurrence",
        ["FREQUENT", "INFREQUENT"],
        index=["FREQUENT", "INFREQUENT"].index(st.session_state.pattern_to_add["occurrence"]),
        key="pattern_occurrence"
    )

    col1, col2 = st.columns([0.6, 0.4])
    with col1:
        feature_to_add = st.selectbox(
            "Feature to add to pattern",
            options=[
                col for col, _ in state["columns"].items()
                if col not in st.session_state.pattern_to_add["features"]
            ],
            key="feature_to_add"
        )
    with col2:
        st.write("")
        st.write("")
        if st.button("Add feature to pattern", type="secondary", width="stretch"):
            st.session_state.pattern_to_add["features"][feature_to_add] = None

    for i, (feature_name, feature_val) in enumerate(
        list(st.session_state.pattern_to_add["features"].items())
    ):
        col1, col2, col3, col4 = st.columns([0.25, 0.5, 0.15, 0.1])
        with col1:
            st.write("")
            st.write("")
            st.markdown(f"**{feature_name}**")
        with col3:
            st.write("")
            st.write("")
            is_null = st.checkbox(
                "None",
                value=feature_val is None,
                key=f"{i}_null"
            )
        with col2:
            if is_null:
                feature_val = None
            elif state["columns"][feature_name]["type"] in ["Categorical", "Binary"]:
                categories = state["columns"][feature_name]["categories"].split(",")
                categories = [cat.split("-")[0].strip() for cat in categories]
                if isinstance(feature_val, list):
                    default_vals = [str(v) for v in feature_val if str(v) in categories]
                elif feature_val is not None and str(feature_val) in categories:
                    default_vals = [str(feature_val)]
                else:
                    default_vals = []
                feature_val = st.multiselect(
                    feature_name,
                    options=categories,
                    default=default_vals
                )
                if len(feature_val) == 1:
                    feature_val = feature_val[0]
                elif len(feature_val) == 0:
                    feature_val = None
            elif state["columns"][feature_name]["type"] in [
                "Continuous Real", "Continuous Integer"
            ]:
                subcol1, subcol2 = st.columns(2)
                with subcol1:
                    min_val = st.number_input(
                        "Minimum",
                        step= 1 if state["columns"][feature_name]["type"] == "Continuous Integer" \
                            else None,
                        value= 0 if feature_val is None else feature_val.get("min", 0.0),
                        key=f"{i}_min"
                    )
                with subcol2:
                    max_val = st.number_input(
                        "Maximum",
                        step=1 if state["columns"][feature_name]["type"] == "Continuous Integer" \
                            else None,
                        value= 0 if feature_val is None else feature_val.get("max", 1.0),
                        key=f"{i}_max"
                    )
                feature_val = {"min": min_val, "max": max_val}
        with col4:
            st.write("")
            st.write("")
            if st.button(
                "X",
                key=f"remove_feature_create_{i}",
                type="secondary",
                width="stretch"
            ):
                del st.session_state.pattern_to_add["features"][feature_name]
        if feature_name in st.session_state.pattern_to_add["features"]:
            st.session_state.pattern_to_add["features"][feature_name] = feature_val

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save changes", type="primary", width="stretch"):
            p_id = max([p["id"] for p in patterns]+[-1]) + 1
            st.session_state.pattern_to_add["id"] = p_id
            patterns.append(st.session_state.pattern_to_add)
            st.session_state.pop("pattern_to_add", None)
            state.pop("undetected_patterns", None)
            state.pop("context_report", None)
            st.rerun()
    with col2:
        if st.button("Back", type="secondary", width="stretch"):
            st.session_state.pop("pattern_to_add", None)
            st.rerun()

@st.dialog("Edit Pattern", width='medium')
def _edit_pattern_modal(state, pattern: dict, p_id: int) -> None:
    if "edit_pattern" not in st.session_state \
        or p_id != st.session_state.edit_pattern.get("id", -1):
        actual_pattern = next(
            (p for p in state["patterns"]["patterns"] \
             if p["description"] == pattern["description"]),
            None
        )
        st.session_state.edit_pattern = copy.deepcopy(actual_pattern)
    st.session_state.edit_pattern["description"] = st.text_area(
        "Pattern Description",
        value=st.session_state.edit_pattern["description"],
        key="pattern_desc"
    )

    st.session_state.edit_pattern["occurrence"] = st.selectbox(
        "Pattern Occurrence",
        ["FREQUENT", "INFREQUENT"],
        index=["FREQUENT", "INFREQUENT"].index(st.session_state.edit_pattern["occurrence"]),
        key="pattern_occurrence"
    )

    col1, col2 = st.columns([0.6, 0.4])
    with col1:
        feature_to_add = st.selectbox(
            "Feature to add to pattern",
            options=[
                col for col, _ in state["columns"].items()
                if col not in st.session_state.edit_pattern["features"]
            ],
            key="feature_to_add"
        )
    with col2:
        st.write("")
        st.write("")
        if st.button("Add feature to pattern", type="secondary", width="stretch"):
            st.session_state.edit_pattern["features"][feature_to_add] = None

    for i, (feature_name, feature_val) in enumerate(
        list(st.session_state.edit_pattern["features"].items())
    ):
        col1, col2, col3, col4 = st.columns([0.25, 0.5, 0.15, 0.1])
        with col1:
            st.write("")
            st.write("")
            st.markdown(f"**{feature_name}**")
        with col3:
            st.write("")
            st.write("")
            is_null = st.checkbox(
                "None",
                value=feature_val is None,
                key=f"{i}_null"
            )
        with col2:
            if is_null:
                feature_val = None
            elif state["columns"][feature_name]["type"] in ["Categorical", "Binary"]:
                categories = state["columns"][feature_name]["categories"].split(",")
                categories = [cat.split("-")[0].strip() for cat in categories]
                if isinstance(feature_val, list):
                    default_vals = [str(v) for v in feature_val if str(v) in categories]
                elif feature_val is not None and str(feature_val) in categories:
                    default_vals = [str(feature_val)]
                else:
                    default_vals = []
                feature_val = st.multiselect(
                    feature_name,
                    options=categories,
                    default=default_vals
                )
                if len(feature_val) == 1:
                    feature_val = feature_val[0]
                elif len(feature_val) == 0:
                    feature_val = None
            elif state["columns"][feature_name]["type"] in [
                "Continuous Real", "Continuous Integer"
            ]:
                subcol1, subcol2 = st.columns(2)
                with subcol1:
                    min_val = st.number_input(
                        "Minimum",
                        step= 1 if state["columns"][feature_name]["type"] == "Continuous Integer" \
                            else None,
                        value= 0 if feature_val is None else feature_val.get("min", 0.0),
                        key=f"{i}_min"
                    )
                with subcol2:
                    max_val = st.number_input(
                        "Maximum",
                        step=1 if state["columns"][feature_name]["type"] == "Continuous Integer" \
                            else None,
                        value= 0 if feature_val is None else feature_val.get("max", 1.0),
                        key=f"{i}_max"
                    )
                feature_val = {"min": min_val, "max": max_val}
        with col4:
            st.write("")
            st.write("")
            if st.button(
                "X",
                key=f"remove_feature_{i}",
                type="secondary",
                width="stretch"
            ):
                del st.session_state.edit_pattern["features"][feature_name]
        if feature_name in st.session_state.edit_pattern["features"]:
            st.session_state.edit_pattern["features"][feature_name] = feature_val

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save changes", type="primary", width="stretch"):
            state["patterns"]["patterns"] = [
                p if p["description"] != pattern["description"] else st.session_state.edit_pattern
                for p in state["patterns"]["patterns"]
            ]
            st.session_state.pop("edit_pattern", None)
            state.pop("undetected_patterns", None)
            state.pop("context_report", None)
            st.rerun()
    with col2:
        if st.button("Back", type="secondary", width="stretch"):
            st.session_state.pop("edit_pattern", None)
            st.rerun()

@st.dialog("Ignore Undetected Pattern", width="small")
def _ignore_undetected_pattern(state, undetected_patterns: dict, pattern: dict) -> None:
    st.warning(
        f"Are you sure you want to ignore the pattern ```{pattern['features']}```?\n"
        "This action cannot be undone."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Yes, ignore pattern", type="primary", width="stretch"):
            for key, pattern_list in undetected_patterns.items():
                state["undetected_patterns"][key] = [
                    p for p in pattern_list
                    if p["features"] != pattern["features"]
                ]
            st.session_state.pending_toast.append(
                {
                    "text": f"Undetected Pattern '{pattern['features']}' ignored.",
                    "icon": "✅"
                }
            )
            st.rerun()
    with col2:
        if st.button("No, keep pattern", type="secondary", width="stretch"):
            st.rerun()

@st.dialog("Delete Undetected Pattern", width="small")
def _delete_undetected_pattern(
        state,
        pattern: dict
    ) -> None:

    st.warning(
        "Are you sure you want to remove all samples "
        f"from the pattern ```{pattern['features']}```?\n"
        "This action cannot be undone."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Yes, remove samples", type="primary", width="stretch"):
            mask = pd.Series(True, index=state["dataset"].index)
            eps = 1e-6

            for feature_name, feature_values in pattern["features"].items():
                if feature_values is None:
                    mask &= state["dataset"][feature_name].isna()
                elif isinstance(feature_values, list):
                    mask &= state["dataset"][feature_name].astype(str).isin(
                        [str(v) for v in feature_values]
                    )
                elif isinstance(feature_values, dict) \
                    and "min" in feature_values and "max" in feature_values:
                    mask = mask & (
                            (state["dataset"][feature_name] >= feature_values["min"] - eps) &
                            (state["dataset"][feature_name] <= feature_values["max"] + eps)
                        )
                else:
                    mask &= state["dataset"][feature_name].astype(str) == str(feature_values)
                mask &= mask.fillna(False)
            state["dataset"].drop(index=state["dataset"][mask].index, inplace=True)
            st.session_state.pending_toast.append(
                {
                    "text": f"Samples from undetected pattern '{pattern['features']}' removed.",
                    "icon": "✅"
                }
            )
            handle_dataset_change(
                state,
                reset_report=True,
                dataset_changed=True
            )
    with col2:
        if st.button("No, keep samples", type="secondary", width="stretch"):
            st.rerun()

@st.dialog("Ignore Pattern", width="small")
def _ignore_pattern(state, patterns: list, pattern: dict) -> None:
    st.warning(
        f"Are you sure you want to ignore the pattern ```{pattern['description']}```?\n"
        "This action cannot be undone."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Yes, ignore pattern", type="primary", width="stretch"):
            state["patterns"]["patterns"] = [
                p for p in state["patterns"]["patterns"]
                if p["description"] != pattern["description"]
            ]
            state["context_report"] = [
                p for p in patterns
                if p["description"] != pattern["description"]
            ]
            state.pop("undetected_patterns", None)
            st.session_state.pending_toast.append(
                {
                    "text": f"Pattern '{pattern['description']}' ignored.",
                    "icon": "✅"
                }
            )
            st.rerun()
    with col2:
        if st.button("No, keep pattern", type="secondary", width="stretch"):
            st.rerun()

@st.dialog("Delete Pattern", width="small")
def _delete_pattern(
        state,
        pattern: dict
    ) -> None:

    st.warning(
        "Are you sure you want to remove all samples "
        f"from the pattern ```{pattern['description']}```?\n"
        "This action cannot be undone."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Yes, remove samples", type="primary", width="stretch"):
            mask = pd.Series(True, index=state["dataset"].index)
            eps = 1e-6

            for feature_name, feature_values in pattern["features"].items():
                if feature_values is None:
                    mask &= state["dataset"][feature_name].isna()
                elif isinstance(feature_values, list):
                    mask &= state["dataset"][feature_name].astype(str).isin(
                        [str(v) for v in feature_values]
                    )
                elif isinstance(feature_values, dict) \
                    and "min" in feature_values and "max" in feature_values:
                    mask = mask & (
                            (state["dataset"][feature_name] >= feature_values["min"] - eps) &
                            (state["dataset"][feature_name] <= feature_values["max"] + eps)
                        )
                else:
                    mask &= state["dataset"][feature_name].astype(str) == str(feature_values)
                mask &= mask.fillna(False)
            state["dataset"].drop(index=state["dataset"][mask].index, inplace=True)
            state.pop("undetected_patterns", None)
            st.session_state.pending_toast.append(
                {
                    "text": f"Samples from pattern '{pattern['description']}' removed.",
                    "icon": "✅"
                }
            )
            handle_dataset_change(
                state,
                reset_report=True,
                dataset_changed=True
            )
    with col2:
        if st.button("No, keep samples", type="secondary", width="stretch"):
            st.rerun()

@typechecked
def _format_context_checking(state, context_checking_results: list[dict], node = None) -> None:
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

                html_col, btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(
                    [0.6, 0.1, 0.1, 0.1, 0.1]
                )
                with btn_col1:
                    if node is None:
                        if st.button(
                            "👁 Ignore",
                            key=f"ignore_context_{counter}",
                            help="Ignore this pattern",
                            width="stretch"
                        ):
                            _ignore_pattern(
                                state,
                                state.context_report,
                                pattern
                            )
                    else:
                        if st.button(
                            "👁 Ignore",
                            key=f"ignore_context_{counter}",
                            help="Ignore this pattern",
                            width="stretch"
                        ):
                            _ignore_pattern(
                                node.state,
                                node.state["context_report"],
                                pattern
                            )
                with btn_col2:
                    if st.button(
                        "✖ Remove",
                        key=f"remove_context_{counter}",
                        help="Remove samples matching this pattern",
                        disabled=not pattern["matching_rows"],
                        width="stretch"
                    ):
                        _delete_pattern(
                            state,
                            pattern
                        )
                with btn_col3:
                    if st.button(
                        "➕ Create samples",
                        key=f"create_context_{counter}",
                        help="Synthetically create samples for this pattern",
                        width="stretch"
                    ):
                        if node is None:
                            create_samples_modal(pattern=pattern, state=state, node=node)
                        else:
                            missing_pattern_modal(node=node, pattern=pattern, notification=None)

                with btn_col4:
                    if st.button(
                        "✏️ Edit",
                        key=f"edit_context_{counter}",
                        help="Edit this pattern",
                        width="stretch"
                    ):
                        if node is None:
                            _edit_pattern_modal(
                                state=state,
                                pattern=pattern,
                                p_id=pattern.get("id", -1)
                            )
                        else:
                            _edit_pattern_modal(
                                state=state,
                                pattern=pattern,
                                p_id=pattern.get("id", -1)
                            )
                with html_col:
                    st.markdown(
                        get_patterns_html(pattern, after_search=True),
                        unsafe_allow_html=True
                    )

                counter+=1

@typechecked
def _render_undetected_pattern_card(state, pattern: dict, i: int, j: int, node = None) -> bool:
    key = f"{i}_pattern_{j}"

    if key not in state["undetected_selections"]:
        state["undetected_selections"][key] = False

    with st.container(border=True):
        (check_col, pattern_col, occurrence_button,
        btn_col1, btn_col2, btn_col3) = st.columns([0.02, 0.4, 0.2, 0.11, 0.11, 0.16])
        with occurrence_button:
            pattern["occurrence"] = st.selectbox(
                "Occurrence",
                options=["FREQUENT", "INFREQUENT"],
                key=f"{i}_{j}_occurrence"
            )
        with btn_col1:
            if st.button(
                "👁 Ignore",
                key=f"{i}_ignore_{j}",
                help="Ignore this pattern",
                width="stretch"
            ):
                _ignore_undetected_pattern(
                    state,
                    state.undetected_patterns,
                    pattern
                )
        with btn_col2:
            if st.button(
                "✖ Remove",
                key=f"{i}_remove_{j}",
                help="Remove samples matching this pattern",
                width="stretch"
            ):
                _delete_undetected_pattern(
                    state,
                    pattern
                )
        with btn_col3:
            if st.button(
                "➕ Create samples",
                key=f"{i}_create_{j}",
                help="Synthetically create samples for this pattern",
                width="stretch"
            ):
                if node is None:
                    create_samples_modal(pattern=pattern, state=state, node=node)
                else:
                    missing_pattern_modal(node=node, pattern=pattern, notification=None)
        with check_col:
            selected = st.checkbox(
                " ",
                key=key,
                value=state["undetected_selections"][key]
            )
            state["undetected_selections"][key] = selected
        with pattern_col:
            for feature, value in pattern["features"].items():
                if isinstance(value, dict) and "min" in value and "max" in value:
                    st.markdown(f"- {feature}: [{value['min']}, {value['max']}]")
                elif isinstance(value, list):
                    st.markdown(f"- {feature}: {', '.join(map(str, value))}")
                else:
                    st.markdown(f"- {feature}: {value}")
            st.caption(f"Contains {pattern['count']} samples.")
    return selected

@st.dialog("Change method / parameters", width="medium")
def _undetected_pattern_config_modal(state):
    methods_parameter_options = {
        "HDBSCAN": {
            "min_cluster_size": {
                "default": int(state["dataset"].shape[0]*0.05),
                "min": 2,
                "max": state["dataset"].shape[0],
                "can_be_none": False
            },
            "min_samples": {
                "default": None,
                "min": 1,
                "max": state["dataset"].shape[0],
                "can_be_none": True
            },
            "cluster_selection_epsilon": {
                "default": 0.0,
                "min": 0.0,
                "max": 0.5,
                "step": 0.01,
                "can_be_none": False
            },
            "max_cluster_size": {
                "default": None,
                "min": 2,
                "max": state["dataset"].shape[0],
                "can_be_none": True
            },
            "metric": {
                "default": "euclidean",
                "options": ["cityblock", "cosine", "euclidean",
                            "l1", "l2", "manhattan", "nan_euclidean",
                            "minkowski", "braycurtis", "canberra",
                            "chebyshev", "correlation", "dice",
                            "hamming", "jaccard", "kulsinski",
                            "mahalanobis", "minkowski", "rogerstanimoto",
                            "russellrao", "seuclidean", "sokalmichener",
                            "sokalsneath", "sqeuclidean", "yule"],
                "can_be_none": False
            },
            "alpha": {
                "default": 1.0,
                "min": 0.1,
                "max": 3.0,
                "step": 0.1,
                "can_be_none": False
            },
            "algorithm": {
                "default": "auto",
                "options": ["auto", "brute", "kd_tree", "ball_tree"],
                "can_be_none": False
            },
            "cluster_selection_method": {
                "default": "eom",
                "options": ["eom", "leaf"],
                "can_be_none": False
            },
            "allow_single_cluster": {
                "default": False,
                "options": [True, False],
                "can_be_none": False
            }
        },
        "DBSCAN": {
            "eps": {
                "default": 0.5,
                "min": 0.1,
                "max": 1.0,
                "step": 0.1,
                "can_be_none": False
            },
            "min_samples": {
                "default": "min_samples",
                "min": 1,
                "max": state["dataset"].shape[0],
                "can_be_none": False
            },
            "metric": {
                "default": "euclidean",
                "options": ["cityblock", "cosine", "euclidean",
                            "l1", "l2", "manhattan", "nan_euclidean",
                            "minkowski", "braycurtis", "canberra",
                            "chebyshev", "correlation", "dice",
                            "hamming", "jaccard", "kulsinski",
                            "mahalanobis", "minkowski", "rogerstanimoto",
                            "russellrao", "seuclidean", "sokalmichener",
                            "sokalsneath", "sqeuclidean", "yule"],
                "can_be_none": False
            },
            "algorithm": {
                "default": "auto",
                "options": ["auto", "brute", "kd_tree", "ball_tree"],
                "can_be_none": False
            },
            "p": {
                "dependency": {"metric": "minkowski"},
                "default": 2,
                "min": 1,
                "max": 5,
                "step": 1,
                "can_be_none": False
            },
        },
        "OPTICS": {
            "min_samples": {
                "default": 5,
                "min": 1,
                "max": state["dataset"].shape[0],
                "can_be_none": False
            },
            "max_eps": {
                "default": None,
                "min": 0.01,
                "max": 1.0,
                "step": 0.01,
                "can_be_none": True
            },
            "metric": {
                "default": "minkowski",
                "options": ["cityblock", "cosine", "euclidean",
                            "l1", "l2", "manhattan", "nan_euclidean",
                            "minkowski", "braycurtis", "canberra",
                            "chebyshev", "correlation", "dice",
                            "hamming", "jaccard", "kulsinski",
                            "mahalanobis", "minkowski", "rogerstanimoto",
                            "russellrao", "seuclidean", "sokalmichener",
                            "sokalsneath", "sqeuclidean", "yule"],
                "can_be_none": False
            },
            "p": {
                "dependency": {"metric": "minkowski"},
                "default": 2,
                "min": 1,
                "max": 5,
                "step": 1,
                "can_be_none": False
            },
            "cluster_method": {
                "default": "xi",
                "options": ["xi", "dbscan"],
                "can_be_none": False
            },
            "eps": {
                "dependency": {"cluster_method": "dbscan"},
                "default": None,
                "min": 0.1,
                "max": 1.0,
                "step": 0.1,
                "can_be_none": True
            },
            "xi": {
                "dependency": {"cluster_method": "xi"},
                "default": 0.05,
                "min": 0.01,
                "max": 1.0,
                "step": 0.01,
                "can_be_none": False
            },
            "predecessor_correction": {
                "dependency": {"cluster_method": "xi"},
                "default": True,
                "options": [True, False],
                "can_be_none": False
            },
            "min_cluster_size": {
                "dependency": {"cluster_method": "xi"},
                "default": None,
                "min": 0.01,
                "max": 1.0,
                "step": 0.01,
                "can_be_none": True
            },
            "algorithm": {
                "default": "auto",
                "options": ["auto", "brute", "kd_tree", "ball_tree"],
                "can_be_none": False
            }
        }
    }

    st.markdown("### Select method and parameters for undetected pattern search")

    method = st.selectbox(
        "Method",
        ["HDBSCAN", "DBSCAN", "OPTICS"],
        index=0
    )
    st.markdown(f"#### Method selected: {method}")
    param_options = methods_parameter_options.get(method, {})
    params = {}
    for param_name, param_info in param_options.items():
        if "dependency" in param_info:
            dep_name, dep_value = next(iter(param_info["dependency"].items()))
            if params.get(dep_name) != dep_value:
                continue
        if param_info.get("can_be_none", False):
            set_to_none = False if param_info["default"] is not None else True
            c1, c2 = st.columns([0.8, 0.2])
            if c2.checkbox("Set to None", value=set_to_none, key=f"{param_name}_none_checkbox"):
                set_to_none = True
            with c1:
                if "step" in param_info:
                    params[param_name] = st.slider(
                        param_name,
                        value=param_info["default"],
                        min_value=param_info["min"],
                        max_value=param_info["max"],
                        step=param_info["step"],
                        key=f"{method}_{param_name}",
                        disabled=set_to_none
                    )
                else:
                    params[param_name] = st.slider(
                        param_name,
                        value=param_info["default"],
                        min_value=param_info["min"],
                        max_value=param_info["max"],
                        step=1,
                        key=f"{method}_{param_name}",
                        disabled=set_to_none
                    )
            if set_to_none:
                params[param_name] = None
        elif "options" in param_info:
            params[param_name] = st.selectbox(
                param_name,
                param_info["options"],
                index=param_info["options"].index(param_info["default"]),
                key=f"{method}_{param_name}"
            )
        elif "step" in param_info:
            params[param_name] = st.slider(
                param_name,
                value=param_info["default"],
                min_value=param_info["min"],
                max_value=param_info["max"],
                step=param_info["step"],
                key=f"{method}_{param_name}"
            )
        else:
            params[param_name] = st.slider(
                param_name,
                value=param_info["default"],
                min_value=param_info["min"],
                max_value=param_info["max"],
                step=1,
                key=f"{method}_{param_name}"
            )

    if st.button("Save and recalculate:", width="stretch"):
        state.pop("undetected_patterns", None)
        st.session_state.method_chosen_and_params = {"method": method, "params": params}
        state.pop("undetected_selections",None)

        pattern = re.compile(r"^\d+_pattern_\d+$")

        for key in list(st.session_state.keys()):
            if pattern.match(key):
                st.session_state.pop(key, None)

        log.info("[Data Profiling] Undetected pattern search method/parameters updated."
                 " Triggering recalculation.")
        st.rerun()

@st.dialog(title="Generate extra patterns with LLM", width="large")
def _generate_extra_patterns(state):
    if "new_patterns" not in st.session_state:
        with st.spinner("Generating extra patterns with LLM..."):
            st.session_state.new_patterns = get_context_patterns(
                llm_model=config["llm_agents"]["pattern"],
                dataset_name=state["card_json"]["summary"]["dataset_name"],
                context={
                    "Context": state["card_json"]["summary"]["dataset_description"],
                    "Features": state["context_features"]
                },
                logger=state["logger"]
            )
    for pattern in st.session_state.new_patterns["patterns"]:
        with st.container(border=True):
            st.markdown(f"### {pattern['description']}")
            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                pattern_html = get_patterns_html(pattern, after_search=False)
                st.markdown(pattern_html, unsafe_allow_html=True)
            with col2:
                if st.button(
                    "Ignore pattern",
                    type="secondary",
                    width="stretch",
                    key=f"ignore_new_{pattern['description']}"
                ):
                    st.session_state.new_patterns["patterns"] = [
                        p for p in st.session_state.new_patterns["patterns"]
                        if p["description"] != pattern["description"]
                    ]
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Add remaining patterns to environment", type="primary", width="stretch"):
            if "patterns" not in state:
                state["patterns"] = {"patterns": []}
            state["patterns"]["patterns"].extend(
                st.session_state.new_patterns["patterns"]
            )
            state.pop("undetected_patterns", None)
            state.pop("context_report", None)
            st.session_state.pending_toast.append(
                {
                    "text": f"Added {len(st.session_state.new_patterns['patterns'])} "
                            "new patterns to the environment!",
                    "icon": "✅"
                }
            )
            st.session_state.pop("new_patterns")
            st.rerun()
    with col2:
        if st.button("Discard remaining patterns", type="secondary", width="stretch"):
            st.session_state.pop("new_patterns")
            st.session_state.pending_toast.append(
                {
                    "text": "Discarded new patterns.",
                    "icon": "ℹ️"
                }
            )
            st.rerun()
    return

def render_patterns(state, node = None):
    """
    Function to render the patterns section in the Streamlit app.

    Args:
        state (dict): The current state of the application.
        node (optional): The overall node object.
    """
    col1, col2 = st.columns([0.8, 0.2])
    with col1:
        st.markdown("## Data Patterns")
    with col2:
        if node is None:
            st.write("")
            if st.button("Generate extra patterns with LLM", width="stretch"):
                _generate_extra_patterns(state)
        else:
            if st.button("Send new/updated patterns to central node", width="stretch"):
                _send_patterns_to_central_node(state, node)
                st.session_state.pending_toast.append(
                    {
                        "text": "New/updated patterns sent to central node.",
                        "icon": "✅"
                    }
                )
                st.rerun()

    if "pending_toast" in st.session_state:
        if len(st.session_state.pending_toast) > 0:
            toast_info = st.session_state.pop("pending_toast")
            for toast in toast_info:
                st.toast(toast["text"], icon=toast.get("icon", "ℹ️"), duration="long")
            st.session_state.pending_toast = []

    if "patterns" not in state:
        with st.spinner("Checking data context..."):
            log.info("[Data Profiling] Starting context pattern generation")
            llm_patterns, context_report = generate_context_patterns(
                llm_model = config["llm_agents"]["pattern"],
                dataset_name = state["card_json"]["summary"]["dataset_name"],
                context = {
                    "Context": state["card_json"]["summary"]["dataset_description"],
                    "Features": state["context_features"]
                },
                logger = state["logger"],
                dataset = state["dataset"].copy()
            )

            p_id = 0
            for pattern in llm_patterns["patterns"]:
                pattern["id"] = p_id
                p_id += 1
            state["patterns"] = llm_patterns

            state["context_report"] = context_report
            log.info("[Data Profiling] Context pattern generation completed")

    if "context_report" not in state:
        state["context_report"] = search_patterns_in_dataset(
            state["patterns"]["patterns"],
            state["dataset"].copy()
        )

    _format_context_checking(state, state["context_report"], node)
    st.divider()
    st.markdown("### Searching for Undetected Patterns")

    categorical_features = [
        feature for feature, info in state["columns"].items()
        if info["type"] in ["Categorical","Binary"]
    ]
    numerical_features = [
        feature for feature, info in state["columns"].items()
        if info["type"] in ["Continuous Real","Continuous Integer"]
    ]
    operation_df = state["dataset"].copy()
    operation_df[categorical_features] = operation_df[categorical_features].astype(str).fillna("__MISSING__")
    operation_df[numerical_features] = operation_df[numerical_features].fillna(-9999)

    if "method_chosen_and_params" not in st.session_state:
        st.session_state.method_chosen_and_params = {
            "method": "HDBSCAN" if operation_df.isna().sum().sum() == 0 \
                else "DecisionTree",
            "params": {"min_cluster_size": int(state["dataset"].shape[0]*0.05)}
        }

    if st.button(
        "Change detection method / parameters",
        key="change_method_button",
        width="stretch"
    ):
        _undetected_pattern_config_modal(state)

    if "undetected_patterns" not in state:
        with st.spinner("Searching for patterns not detected by the model..."):
            log.info("[Data Profiling] Starting undetected pattern search with method: %s,"
                     " parameters: %s", st.session_state.method_chosen_and_params["method"],
                    st.session_state.method_chosen_and_params["params"]
                )
            state["undetected_patterns"] = find_undetected_patterns(
                state["patterns"]["patterns"],
                operation_df.copy(),
                method_chosen_and_params=st.session_state.method_chosen_and_params
            )
            log.info("[Data Profiling] Undetected pattern search completed.")

    save_patterns = []

    if "undetected_selections" not in state:
        state["undetected_selections"] = {}

    for i, (pattern_desc, undetected_patterns) in enumerate(state["undetected_patterns"].items()):
        with st.expander(f"{pattern_desc}", expanded=False):

            if not undetected_patterns:
                st.markdown("_No undetected patterns found._")
                continue

            parent_pattern = next(
                (p for p in state["patterns"]["patterns"] if p["description"] == pattern_desc),
                None
            )

            full_patterns = [parent_pattern] if parent_pattern else []
            labels = ["Detected Pattern"] if parent_pattern else []
            for j, p in enumerate(undetected_patterns):
                full_patterns.append(p)
                labels.append(f"Undetected Pattern {j+1}")

            fig = plot_pattern_ranges(full_patterns, labels=labels)
            if fig:
                st.plotly_chart(fig, width='stretch', key=f"{i}_fig")

            st.markdown("**Possibly undetected patterns** - select any that might be a pattern:")
            selected = []
            for j, pattern in enumerate(undetected_patterns):
                pattern["description"] = (
                    f"LLM-undetected pattern with features: {pattern["features"]}"
                )
                checked = _render_undetected_pattern_card(state, pattern, i, j, node)
                if checked:
                    selected.append(pattern)

            if selected:
                log.info(
                    "[Data Profilling] User selected %d undetected patterns related to '%s' for saving.",
                    len(selected), pattern_desc
                )
                st.success(f"{len(selected)} pattern(s) selected.")
                save_patterns.extend(selected)

    if st.button(
        "Save selected undetected patterns",
        key="save_undetected_button",
        width="stretch"
    ):
        p_id = max([p.get("id", -1) for p in state["patterns"]["patterns"]]+[-1]) + 1
        for pattern in save_patterns:
            if pattern["description"] in [p["description"] \
               for p in state["patterns"]["patterns"]]:
                continue
            aux_pattern = {
                "description": pattern["description"],
                "features": pattern["features"],
                "occurrence": pattern.get("occurrence", "UNKNOWN"),
                "id": pattern.get("id", p_id)
            }
            state["patterns"]["patterns"].append(aux_pattern)
            p_id += 1
        state.pop("undetected_patterns", None)
        state.pop("context_report", None)
        state.pop("undetected_selections", None)
        st.rerun()

    state["card_json"]["dataset_overview"]["patterns"] = state["context_report"].copy()

    if st.button(
        "Add new pattern",
        type="primary",
        key="add_new_pattern_button",
        width="stretch"
    ):
        _create_pattern_modal(state, state["patterns"]["patterns"])

def render_problems(state):
    """
    Function to render the data quality issues in the Streamlit interface.

    Args:
        state (dict): The current node state.
    """
    st.markdown("### Data Quality Issues")

    st.markdown("#### Automatically Detected Issues")

    log.info("[Data Profiling] Starting automatic data quality issues display.")

    data = get_automatic_problems(state)

    st.dataframe(
        data,
        width='stretch',
        hide_index=True,
        column_config={
            "Problem": st.column_config.TextColumn(width="small"),
            "Occurs": st.column_config.TextColumn(width="small"),
            "Details": st.column_config.TextColumn(width="large")
        }
    )

    log.info("[Data Profiling] Automatic problem display completed.")

    st.markdown("#### LLM-based Data Quality Issues Detection")

    if "problems_report" not in state:
        with st.spinner("Detecting data quality issues..."):
            log.info("[Data Profiling] Starting LLM-based data quality issues detection.")
            state["problems_report"] = get_data_problems(
                llm_model=config["llm_agents"]["problems"],
                dataset_name=state["card_json"]["summary"]["dataset_name"],
                context={
                    "Context": state["card_json"]["summary"]["dataset_description"],
                    "Features": state["context_features"]
                    },
                logger=state["logger"],
                report=state["sensitive_report_str"]
            )
            log.info("[Data Profiling] LLM-based problem data quality issues completed.")

    for data_issue in state["problems_report"]["data_issues"]:
        st.markdown(f"- **{data_issue["data_issue"]}**: {data_issue["reasoning"]}")

    # Devia dar opção de deixar um comentário ou algo do genero do porquê do rerun,
    # para a LLM ter isso em conta
    if st.button("Re-run LLM-based problem detection", width="stretch"):
        log.info(
            "[Data Profiling] User triggered re-run of LLM-based data quality issues detection."
        )
        st.session_state.pop("problems_report", None)
        st.rerun()

def render_overview(state):
    """
    Function to render the dataset overview in the Streamlit interface.

    Args:
        state (dict): The current node state.
    """
    log.info("[Data Profiling] Rendering dataset overview.")

    desc = state["report"].table
    overview_data, variable_data = get_overview(desc)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Dataset Overview")
        st.dataframe(
            overview_data,
            width="stretch",
            hide_index=True,
            column_config={
                    "Metric": st.column_config.Column(label="overview_metric_column"),
                    "Value": st.column_config.Column(label="overview_value_column"),
                }
        )

    with col2:
        st.markdown("### Variable Types")
        st.dataframe(
            variable_data,
            width="stretch",
            hide_index=True,
            column_config={
                    "Metric": st.column_config.Column(label="variable_metric_column"),
                    "Value": st.column_config.Column(label="variable_value_column"),
                }
        )

    log.info("[Data Profiling] Dataset overview rendered.")

def render_features(state):
    """
    Function to render the feature statistics in the Streamlit interface.

    Args:
        state (dict): The current node state.
    """
    log.info("[Data Profiling] Rendering feature statistics.")

    st.markdown("### Feature Statistics")
    desc = state["report"].variables
    df = state["dataset"]

    for feature, stats in desc.items():
        st.markdown(f"#### {feature}")

        if stats["type"].lower() == "numeric":
            stats_dict = get_numeric_feature_stats(stats)
            c1, c2, c3 = st.columns(3)
            c1.dataframe(stats_dict["summary_metrics"], width="stretch", hide_index=True)
            c2.dataframe(stats_dict["descriptive_stats"], width="stretch", hide_index=True)
            fig = create_feature_histogram(df, feature)
            c3.plotly_chart(fig)
        else:
            stats_dict = get_categorical_feature_stats(stats)
            c1, c2 = st.columns(2)
            c1.dataframe(stats_dict["summary_metrics"], width="stretch", hide_index=True)
            fig = create_feature_histogram(df, feature)
            c2.plotly_chart(fig)

    log.info("[Data Profiling] Feature statistics rendered.")

def render_interactions(state):
    """
    Function to render the feature interactions in the Streamlit interface.

    Args:
        state (dict): The current node state.
    """
    log.info("[Data Profiling] Rendering feature interactions.")

    st.markdown("### Feature Interactions")

    numeric_cols = get_numeric_features(state["dataset"])
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric features for interaction plots.")
        return

    c1, c2 = st.columns(2)
    feature1 = c1.selectbox("Feature 1", numeric_cols, index=0)
    feature2 = c2.selectbox("Feature 2", numeric_cols, index=1)

    fig = create_interactions_plot(state["dataset"], feature1, feature2)
    st.plotly_chart(fig, width="stretch")

    log.info("[Data Profiling] Feature interactions rendered.")

def render_correlations(state):
    """
    Function to render the correlation heatmap in the Streamlit interface.

    Args:
        state (dict): The current node state.
    """
    log.info("[Data Profiling] Rendering correlations.")

    st.markdown("### Correlations")
    fig = create_correlation_heatmap(state["report"].correlations["auto"])
    st.pyplot(fig)
    plt.close(fig)

    log.info("[Data Profiling] Correlations rendered.")

def render_missing_data(state):
    """
    Function to render the missing data analysis in the Streamlit interface.

    Args:
        state (dict): The current node state.
    """
    log.info("[Data Profiling] Rendering missing data analysis.")

    st.markdown("### Missing Data Analysis")
    df = state["dataset"]

    if df.isnull().sum().sum() == 0:
        st.success("No missing data found in this dataset.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["Matrix", "Bar", "Heatmap", "Dendrogram"])

    with tab1:
        fig = generate_missing_data_figure(df, "matrix")
        st.pyplot(fig)
        plt.close(fig)
    with tab2:
        fig = generate_missing_data_figure(df, "bar")
        st.pyplot(fig)
        plt.close(fig)
    with tab3:
        fig = generate_missing_data_figure(df, "heatmap")
        st.pyplot(fig)
        plt.close(fig)
    with tab4:
        fig = generate_missing_data_figure(df, "dendrogram")
        st.pyplot(fig)
        plt.close(fig)

    log.info("[Data Profiling] Missing data analysis rendered.")

def render_duplicate_rows(state):
    """
    Function to render the duplicate rows in the Streamlit interface.

    Args:
        state (dict): The current node state.
    """
    log.info("[Data Profiling] Rendering duplicate rows.")

    st.markdown("### Duplicate Rows")

    dupes = state["dataset"][state["dataset"].duplicated()]
    if dupes.empty:
        st.success("No duplicate rows found in this dataset.")
    else:
        st.warning(f"{len(dupes)} duplicate rows found.")
        st.dataframe(dupes, width="stretch")

    log.info("[Data Profiling] Duplicate rows rendered.")

def render_sample_data(state):
    """
    Function to render a sample of the dataset in the Streamlit interface.

    Args:
        state (dict): The current node state.
    """
    log.info("[Data Profiling] Rendering sample data.")

    st.markdown("### Sample Data")
    st.dataframe(state["dataset"].head(10), width="stretch")

    log.info("[Data Profiling] Sample data rendered.")

def show_profiling(state = st.session_state, node = None):
    """
    Main function to render the data profiling interface in Streamlit.

    Args:
        state (dict): The current node state.
        node (optional): The overall node object.
    """
    st.title("Data Profiling")

    (overview_tab, problems_tab, patterns_tab, feature_tab,
        interactions_tab, corr_tab, md_tab, dr_tab, sample_tab) = st.tabs([
        "Overview", "Problems", "Patterns", "Features", "Interactions",
        "Correlations", "Missing Data", "Duplicate Rows", "Sample Data"
    ])

    with overview_tab:
        render_overview(state)
    with feature_tab:
        render_features(state)
    with interactions_tab:
        render_interactions(state)
    with corr_tab:
        render_correlations(state)
    with md_tab:
        render_missing_data(state)
    with dr_tab:
        render_duplicate_rows(state)
    with sample_tab:
        render_sample_data(state)
    with problems_tab:
        render_problems(state)
    with patterns_tab:
        render_patterns(state, node)
