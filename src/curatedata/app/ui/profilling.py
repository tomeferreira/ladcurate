import streamlit as st
import re
import matplotlib.pyplot as plt
import logging
import pandas as pd

from helpers import handle_dataset_rollback
from core.profiling import (get_overview, create_correlation_heatmap, generate_context_patterns,
                            find_undetected_patterns, get_numeric_feature_stats,
                            get_categorical_feature_stats, create_feature_histogram,
                            create_interactions_plot, generate_missing_data_figure,
                            get_automatic_problems)
from components.create_samples_modal import create_samples_modal
from src.curatedata.llm.search_patterns import search_patterns_in_dataset
from src.curatedata.llm.prompt_problems import get_data_problems
from src.curatedata.utils.helpers import get_numeric_features
from src.curatedata.plotting.patterns import plot_pattern_ranges
from src.curatedata.utils.helpers import load_config

log = logging.getLogger("streamlit_app")
config = load_config()

def format_feature(name, value):
    if value is None:
        return f"{name}: N/A"
    if isinstance(value, list):
        return f"{name}: {', '.join(str(v) for v in value)}"
    if isinstance(value, dict):
        return f"{name}: [{value['min']}, {value['max']}]"
    return f"{name}: {value}"

def _ignore_undetected_pattern(undetected_patterns: dict, pattern: dict) -> None:
    for key, pattern_list in undetected_patterns.items():
        undetected_patterns[key] = [
            p for p in pattern_list
            if p["features"] != pattern["features"]
        ]
    return undetected_patterns

def _ignore_pattern(patterns: list, pattern: dict) -> None:
    patterns = [
        p for p in patterns
        if p["description"] != pattern["description"]
    ]
    return patterns

def _delete_pattern(
        dataset: pd.DataFrame,
        pattern: dict
    ) -> None:

    mask = pd.Series(True, index=dataset.index)
    eps = 1e-6

    for feature_name, feature_values in pattern["features"].items():
        if feature_values is None:
            mask &= dataset[feature_name].isna()
        elif isinstance(feature_values, list):
            mask = mask & dataset[feature_name].isin(feature_values)
        elif isinstance(feature_values, dict) \
            and "min" in feature_values and "max" in feature_values:
            mask = mask & (
                    (dataset[feature_name] >= feature_values["min"] - eps) &
                    (dataset[feature_name] <= feature_values["max"] + eps)
                )
        else:
            mask = mask & (dataset[feature_name] == feature_values)
        mask &= mask.fillna(False)

    dataset.drop(index=dataset[mask].index, inplace=True)

    return dataset

def _format_context_checking(context_checking_results: list[dict]) -> None:

    occurrence_order = {"COMMON": 0, "UNCOMMON": 1, "RARE": 2}

    sorted_items = sorted(
        context_checking_results,
        key=lambda item: occurrence_order[item["occurrence"]]
    )

    found = [item for item in sorted_items if item["matching_rows"]]
    not_found = [item for item in sorted_items if not item["matching_rows"]]

    counter = 0
    for group_title, group in [("Found Patterns", found), ("Not Found Patterns", not_found)]:
        if not group:
            continue

        st.markdown(f"### {group_title}")

        for pattern in group:
            with st.expander(pattern["description"], expanded=True):

                html_col, btn_col1, btn_col2, btn_col3 = st.columns([0.7, 0.1, 0.1, 0.1])
                with btn_col1:
                    if st.button(
                        "👁 Ignore",
                        key=f"ignore_{counter}",
                        help="Ignore this pattern"
                    ):
                        st.session_state.context_report = _ignore_pattern(
                            st.session_state.context_report,
                            pattern
                        )
                        st.toast("Pattern ignored.", duration="short")
                        st.rerun()
                with btn_col2:
                    if st.button(
                        "✖ Remove",
                        key=f"remove_{counter}",
                        help="Remove samples matching this pattern"
                    ):
                        _delete_pattern(st.session_state.df, pattern)
                        st.session_state.context_report = _ignore_pattern(
                            st.session_state.context_report,
                            pattern
                        )
                        st.toast("Pattern removed from dataset.", duration="short")
                        st.rerun()
                with btn_col3:
                    if st.button(
                        "➕ Create samples",
                        key=f"create_{counter}",
                        help="Synthetically create samples for this pattern"
                    ):
                        create_samples_modal(pattern=pattern)

                # --- Occurrence badge + details ---
                if pattern["occurrence"] == "COMMON":
                    color = "#2ca24c"
                elif pattern["occurrence"] == "UNCOMMON":
                    color = "#e6a23c"
                elif pattern["occurrence"] == "RARE":
                    color = "#e83838"
                else:
                    raise ValueError(f"Unknown occurrence type: {pattern['occurrence']}")

                features_items = "".join(
                    f"<li>{format_feature(name, val)}</li>"
                    for name, val in pattern["features"].items()
                )

                html = (
                    "<div style='display: flex; align-items: center; gap: 20px;'>"

                    # Badge
                    f"<div style='"
                    f"min-width: 120px; height: 120px; "
                    f"border: 4px solid {color}; border-radius: 50%;"
                    f"display: flex; align-items: center; justify-content: center;"
                    f"color: {color}; font-weight: bold; font-size: 20px;'>"
                    f"{pattern['occurrence']}"
                    f"</div>"

                    # Details
                    "<div style='display: flex; flex-direction: column; gap: 4px;'>"
                    f"<p style='margin: 0;'>Count: {pattern['count']}</p>"
                    f"<p style='margin: 0;'>Percentage: {round(pattern['percentage'], 2)}%</p>"
                    "<p style='margin: 0;'>Features:</p>"
                    f"<ul style='margin: 0;'>{features_items}</ul>"
                    "</div>"

                    "</div>"
                )

                # --- Matching rows table ---
                if pattern["matching_rows"]:
                    headers = pattern["matching_rows"][0].keys()
                    table_html = (
                        "<details style='margin-top: 12px;'>"
                        "<summary style='cursor: pointer; font-weight: bold;'>"
                        "Matching Rows (up to 5)</summary>"
                        "<table style='border-collapse: collapse; "
                        "margin-top: 6px; font-size: 13px;'>"
                        "<tr>"
                    )
                    for col in headers:
                        table_html += (
                            f"<th style='border: 1px solid #555; "
                            f"padding: 4px 10px; text-align: left;"
                            f"background-color: #2a2a2a;'>{col}</th>"
                        )
                    table_html += "</tr>"
                    for row in pattern["matching_rows"]:
                        table_html += "<tr>"
                        for val in row.values():
                            table_html += "<td style='border: 1px solid #555;"
                            table_html += f"padding: 4px 10px;'>{val}</td>"
                        table_html += "</tr>"
                    table_html += "</table></details>"
                    html += table_html

                counter+=1

                html_col.markdown(html, unsafe_allow_html=True)

def _render_undetected_pattern_card(pattern: dict, i: int, j: int) -> bool:
    key = f"{i}_pattern_{j}"

    if key not in st.session_state.undetected_selections:
        st.session_state.undetected_selections[key] = False

    with st.container(border=True):
        (check_col, pattern_col, occurrence_button,
        btn_col1, btn_col2, btn_col3) = st.columns([0.02, 0.4, 0.2, 0.11, 0.11, 0.16])
        with occurrence_button:
            pattern["occurrence"] = st.selectbox(
                "Occurrence",
                options=["COMMON", "UNCOMMON", "RARE"],
                key=f"{i}_{j}_occurrence"
            )
        with btn_col1:
            if st.button(
                "👁 Ignore",
                key=f"{i}_ignore_{j}",
                help="Ignore this pattern"
            ):
                st.session_state.undetected_patterns = _ignore_undetected_pattern(
                    st.session_state.undetected_patterns,
                    pattern
                )
                st.toast("Pattern ignored.", duration="short")
                st.rerun()
        with btn_col2:
            if st.button(
                "✖ Remove",
                key=f"{i}_remove_{j}",
                help="Remove samples matching this pattern"
            ):
                _delete_pattern(st.session_state.df, pattern)
                st.session_state.undetected_patterns = _ignore_undetected_pattern(
                    st.session_state.undetected_patterns,
                    pattern
                )
                st.toast("Pattern removed from dataset.", duration="short")
                st.rerun()
        with btn_col3:
            if st.button(
                "➕ Create samples",
                key=f"{i}_create_{j}",
                help="Synthetically create samples for this pattern"
            ):
                create_samples_modal(pattern=pattern)
        with check_col:
            selected = st.checkbox(
                " ",
                key=key,
                value=st.session_state.undetected_selections[key]
            )
            st.session_state.undetected_selections[key] = selected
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
def _undetected_pattern_config_modal():
    methods_parameter_options = {
        "HDBSCAN": {
            "min_cluster_size": {
                "default": 5,
                "min": 2,
                "max": st.session_state.df.shape[0],
                "can_be_none": False
            },
            "min_samples": {
                "default": None,
                "min": 1,
                "max": st.session_state.df.shape[0],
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
                "max": st.session_state.df.shape[0],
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
                "max": st.session_state.df.shape[0],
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
                "max": st.session_state.df.shape[0],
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

    if st.session_state.df.isna().sum().sum() > 0:
        st.markdown(
            "#### Since the dataset contains missing values, "
            "only decision trees are available."
        )
        method = "DecisionTree"
        st.markdown(f"#### Method selected: {method}")
    else:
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
        st.session_state.pop("undetected_patterns", None)
        st.session_state.method_chosen_and_params = {"method": method, "params": params}
        st.session_state.pop("undetected_selections",None)

        pattern = re.compile(r"^\d+_pattern_\d+$")

        for key in list(st.session_state.keys()):
            if pattern.match(key):
                st.session_state.pop(key, None)

        log.info("[Data Profiling] Undetected pattern search method/parameters updated."
                 " Triggering recalculation.")
        st.rerun()

def render_patterns():
    st.markdown("## Data Patterns")
    state = st.session_state

    if "llm_patterns" not in state:
        with st.spinner("Checking data context..."):
            log.info("[Data Profiling] Starting context pattern generation")
            llm_patterns, context_report = generate_context_patterns(
                llm_model = config["llm_agents"]["pattern"],
                dataset_name = st.session_state.card_json["summary"]["dataset_name"],
                context = {
                    "Context": st.session_state.card_json["summary"]["dataset_description"],
                    "Features": st.session_state.context_features
                },
                logger = st.session_state.logger,
                report = st.session_state.report_str,
                dataset = st.session_state.df
            )
            state.llm_patterns = llm_patterns
            state.context_report = context_report
            log.info("[Data Profiling] Context pattern generation completed")

    if "context_report" not in state:
        state.context_report = search_patterns_in_dataset(
            state.llm_patterns["patterns"],
            state.df.copy()
        )

    _format_context_checking(state.context_report)
    st.markdown("---")
    st.markdown("### Searching for Undetected Patterns")

    operation_df = st.session_state.df.copy().fillna(-9999)

    if "method_chosen_and_params" not in st.session_state:
        st.session_state.method_chosen_and_params = {
            "method": "HDBSCAN" if operation_df.isna().sum().sum() == 0 \
                else "DecisionTree",
            "params": {}
        }

    if st.button("Change detection method / parameters", key="change_method_button"):
        _undetected_pattern_config_modal()

    if "undetected_patterns" not in state:
        with st.spinner("Searching for patterns not detected by the model..."):
            log.info("[Data Profiling] Starting undetected pattern search with method: %s,"
                     " parameters: %s", st.session_state.method_chosen_and_params["method"],
                    st.session_state.method_chosen_and_params["params"]
                )
            state.undetected_patterns = find_undetected_patterns(
                state.llm_patterns["patterns"],
                operation_df.copy(),
                method_chosen_and_params=st.session_state.method_chosen_and_params
            )
            log.info("[Data Profiling] Undetected pattern search completed.")

    save_patterns = state.context_report.copy()

    if "undetected_selections" not in st.session_state:
        st.session_state.undetected_selections = {}

    for i, (pattern_desc, undetected_patterns) in enumerate(state.undetected_patterns.items()):
        with st.expander(f"{pattern_desc}", expanded=False):

            if not undetected_patterns:
                st.markdown("_No undetected patterns found._")
                continue

            parent_pattern = next(
                (p for p in state.llm_patterns["patterns"] if p["description"] == pattern_desc),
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

            st.markdown("**Possibly undetected patterns** — select any that might be a pattern:")
            selected = []
            for j, pattern in enumerate(undetected_patterns):
                pattern["description"] = f"LLM-undetected pattern related to: {pattern_desc}"
                checked = _render_undetected_pattern_card(pattern, i, j)
                if checked:
                    selected.append(pattern)

            if selected:
                log.info(
                    "[Data Profilling] User selected %d undetected patterns related to '%s' for saving.",
                    len(selected), pattern_desc
                )
                st.success(f"{len(selected)} pattern(s) selected.")
                save_patterns.extend(selected)

    st.session_state.card_json["dataset_overview"]["patterns"] = save_patterns

def render_problems():
    """Placeholder for problem detection and visualization."""
    st.markdown("### Data Problems")

    st.markdown("#### Automatically Detected Problems")

    log.info("[Data Profiling] Starting automatic problem display.")

    data = get_automatic_problems(st.session_state)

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

    st.markdown("#### LLM-based Problem Detection")

    if "problems_report" not in st.session_state:
        with st.spinner("Detecting data problems..."):
            log.info("[Data Profiling] Starting LLM-based problem detection.")
            st.session_state.problems_report = get_data_problems(
                llm_model=config["llm_agents"]["problems"],
                dataset_name=st.session_state.card_json["summary"]["dataset_name"],
                context={
                    "Context": st.session_state.card_json["summary"]["dataset_description"],
                    "Features": st.session_state.context_features
                    },
                logger=st.session_state.logger,
                report=st.session_state.report_str
            )
            log.info("[Data Profiling] LLM-based problem detection completed.")

    for data_issue in st.session_state.problems_report["data_issues"]:
        st.markdown(f"- **{data_issue["data_issue"]}**: {data_issue["reasoning"]}")

    # Devia dar opção de deixar um comentário ou algo do genero do porquê do rerun,
    # para a LLM ter isso em conta
    if st.button("Re-run LLM-based problem detection", width="stretch"):
        log.info("[Data Profiling] User triggered re-run of LLM-based problem detection.")
        st.session_state.pop("problems_report", None)
        st.rerun()

def render_overview():

    log.info("[Data Profiling] Rendering dataset overview.")

    desc = st.session_state.report.table
    overview_data, variable_data = get_overview(desc)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Dataset Overview")
        st.dataframe(
            overview_data,
            width="stretch",
            hide_index=True,
            column_config={
                    "Metric": st.column_config.Column(label=" "),
                    "Value": st.column_config.Column(label=" "),
                }
        )

    with col2:
        st.markdown("### Variable Types")
        st.dataframe(
            variable_data,
            width="stretch",
            hide_index=True,
            column_config={
                    "Metric": st.column_config.Column(label=" "),
                    "Value": st.column_config.Column(label=" "),
                }
        )

    log.info("[Data Profiling] Dataset overview rendered.")

def render_features():

    log.info("[Data Profiling] Rendering feature statistics.")

    st.markdown("### Feature Statistics")
    desc = st.session_state.report.variables
    df = st.session_state.df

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

def render_interactions():
    log.info("[Data Profiling] Rendering feature interactions.")

    st.markdown("### Feature Interactions")

    numeric_cols = get_numeric_features(st.session_state.df)
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric features for interaction plots.")
        return

    c1, c2 = st.columns(2)
    feature1 = c1.selectbox("Feature 1", numeric_cols, index=0)
    feature2 = c2.selectbox("Feature 2", numeric_cols, index=1)

    fig = create_interactions_plot(st.session_state.df, feature1, feature2)
    st.plotly_chart(fig, width="stretch")

    log.info("[Data Profiling] Feature interactions rendered.")

def render_correlations():
    log.info("[Data Profiling] Rendering correlations.")

    st.markdown("### Correlations")
    fig = create_correlation_heatmap(st.session_state.report.correlations["auto"])
    st.pyplot(fig)
    plt.close(fig)

    log.info("[Data Profiling] Correlations rendered.")

def render_missing_data():
    log.info("[Data Profiling] Rendering missing data analysis.")

    st.markdown("### Missing Data Analysis")
    df = st.session_state.df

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

def render_duplicate_rows():
    log.info("[Data Profiling] Rendering duplicate rows analysis.")

    st.markdown("### Duplicate Rows Analysis")

    dupes = st.session_state.df[st.session_state.df.duplicated()]
    if dupes.empty:
        st.success("No duplicate rows found in this dataset.")
    else:
        st.warning(f"{len(dupes)} duplicate rows found.")
        st.dataframe(dupes, width="stretch")

    log.info("[Data Profiling] Duplicate rows analysis rendered.")

def render_sample_data():
    log.info("[Data Profiling] Rendering sample data.")

    st.markdown("### Sample Data")
    st.dataframe(st.session_state.df.head(10), width="stretch")

    log.info("[Data Profiling] Sample data rendered.")

def _reset_dataset():
    state = st.session_state
    state.df = state.df.copy()
    state.changed = False
    state.logger.log_transformation(
            operation = "Dataset Reset",
            reason = "User Triggered"
        )
    # Por agora fica sempre para o 1º, depois posso alterar
    handle_dataset_rollback(1)

def show_profiling():
    st.title("Data Profiling")
    if "changed" in st.session_state and st.session_state.changed:
        st.button("Reset Dataset", on_click=_reset_dataset)

    (overview_tab, problems_tab, patterns_tab, feature_tab,
        interactions_tab, corr_tab, md_tab, dr_tab, sample_tab) = st.tabs([
        "Overview", "Problems", "Patterns", "Features", "Interactions",
        "Correlations", "Missing Data", "Duplicate Rows", "Sample Data"
    ])

    with overview_tab:
        render_overview()
    with feature_tab:
        render_features()
    with interactions_tab:
        render_interactions()
    with corr_tab:
        render_correlations()
    with md_tab:
        render_missing_data()
    with dr_tab:
        render_duplicate_rows()
    with sample_tab:
        render_sample_data()
    with problems_tab:
        render_problems()
    with patterns_tab:
        render_patterns()
