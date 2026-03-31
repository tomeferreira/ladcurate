import streamlit as st
import matplotlib.pyplot as plt

from helpers import handle_dataset_change
from core.profiling import (get_overview, create_correlation_heatmap, generate_context_patterns,
                            find_undetected_patterns, get_numeric_feature_stats,
                            get_categorical_feature_stats, create_feature_histogram,
                            create_interactions_plot, generate_missing_data_figure)
from src.curatedata.llm.prompt_problems import get_data_problems
from src.curatedata.utils.helpers import get_numeric_features

from src.curatedata.plotting.patterns import plot_pattern_ranges

def _format_context_checking(context_checking_results: dict) -> str:
    found = {k: v for k, v in context_checking_results.items() if v["matching_rows"]}
    not_found = {k: v for k, v in context_checking_results.items() if not v["matching_rows"]}

    context_str = "<div style='display: flex; flex-direction: column; gap: 24px;'>"

    for group_title, group in [("Found Patterns", found), ("Not Found Patterns", not_found)]:
        if not group:
            continue
        context_str += f"<h4 style='margin: 0;'>{group_title}</h4>"
        for pattern_desc, pattern_info in group.items():
            if pattern_info["occurrence"] == "COMMON":
                color = "#2ca24c"
            elif pattern_info["occurrence"] == "UNCOMMON":
                color = "#e6a23c"
            elif pattern_info["occurrence"] == "RARE":
                color = "#e83838"
            else:
                raise ValueError(f"Unknown occurrence type: {pattern_info['occurrence']}")
            context_str += "<div style='display: flex; align-items: center; gap: 20px;'>"
            context_str += (
                "<div style='\n"
                "min-width: 120px;\n"
                "height: 120px;\n"
                f"border: 4px solid {color};\n"
                "border-radius: 50%;\n"
                "display: flex;\n"
                "align-items: center;\n"
                "justify-content: center;\n"
                f"color: {color};\n"
                "font-weight: bold;\n"
                "font-size: 20px;'>\n"
                f"{pattern_info['occurrence']}\n"
                "</div>\n"
            )
            context_str += "<div style='display: flex; flex-direction: column; gap: 4px;'>"
            context_str += f"<h3 style='margin: 0;'>{pattern_desc}</h3>"
            context_str += f"<p style='margin: 0;'>Count: {pattern_info['count']}</p>"
            context_str += (
                    "<p style='margin: 0;'>"
                    f"Percentage: {round(pattern_info["percentage"], 2)}%"
                    "</p>"
                )
            context_str += (
                "<p style='margin: 0;'>"
                f"Features: {', '.join(pattern_info['features'])}</p>"
            )
            if pattern_info["matching_rows"]:
                headers = pattern_info["matching_rows"][0].keys()
                context_str += "<details style='margin-top: 6px;'>"
                context_str += (
                    "<summary style='cursor: pointer; font-weight: bold;'>"
                    "Matching Rows (up to 5)</summary>"
                )
                context_str += (
                    "<table style='border-collapse: collapse; margin-top: 6px; font-size: 13px;'>"
                )
                context_str += "<tr>"
                for col in headers:
                    context_str += (
                        "<th style='border: 1px solid #555; padding: 4px 10px; text-align: left;"
                        f"background-color: #2a2a2a;'>{col}</th>"
                    )
                context_str += "</tr>"
                for row in pattern_info["matching_rows"]:
                    context_str += "<tr>"
                    for val in row.values():
                        context_str += (
                            "<td style='border: 1px solid #555; padding: 4px 10px;'>"
                            f"{val}</td>"
                        )
                    context_str += "</tr>"
                context_str += "</table>"
                context_str += "</details>"
            context_str += "</div>"
            context_str += "</div>"

    context_str += "</div>"
    return context_str

def _render_undetected_pattern_card(pattern: dict, key: str) -> bool:
    with st.container(border=True):
        col1, col2 = st.columns([0.1, 0.9])
        with col1:
            selected = st.checkbox(" ", key=key)
        with col2:
            for feature, value in pattern["features"].items():
                if isinstance(value, dict) and "min" in value and "max" in value:
                    st.markdown(f"- **{feature}**: between {value['min']} and {value['max']}")
                elif isinstance(value, list):
                    st.markdown(f"- **{feature}**: in {', '.join(map(str, value))}")
                else:
                    st.markdown(f"- **{feature}**: {value}")
            st.caption(f"Contains {pattern['occurrence']} samples.")
    return selected


def render_patterns():
    st.markdown("### Data Patterns")
    state = st.session_state

    if "context_report" not in state:
        with st.spinner("Checking data context..."):
            llm_patterns, context_report = generate_context_patterns(
                llm_model = "arcee-ai/trinity-large-preview:free",
                dataset_name = st.session_state.card_json["summary"]["dataset_name"],
                context = {
                    "Context": st.session_state.card_json["summary"]["dataset_description"],
                    "Features": st.session_state.context_features
                },
                logger = st.session_state.logger,
                report = st.session_state.report_str,
                dataset = st.session_state.current_df
            )
            state.llm_patterns = llm_patterns
            state.context_report = context_report

    st.markdown(_format_context_checking(state.context_report), unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### Searching for Undetected Patterns")

    if "undetected_patterns" not in state:
        with st.spinner("Searching for patterns not detected by the model..."):
            state.undetected_patterns = find_undetected_patterns(
                state.llm_patterns["patterns"],
                state.operation_df
            )

    save_patterns = state.llm_patterns["patterns"]

    for i, (pattern_desc, pattern_info) in enumerate(state.undetected_patterns.items()):
        st.markdown(f"**{pattern_desc}**")
        st.plotly_chart(pattern_info["figure"], width='stretch')

        patterns = pattern_info.get("not_detected_patterns", [])
        if not patterns:
            st.markdown("_No undetected patterns found._")
            continue

        parent_pattern = next(
            (p for p in state.llm_patterns["patterns"] if p["description"] == pattern_desc),
            None
        )

        full_patterns = [parent_pattern] if parent_pattern else []
        labels = ["Detected Pattern"] if parent_pattern else []
        for j, p in enumerate(patterns):
            full_patterns.append(p)
            labels.append(f"Undetected Pattern {j+1}")

        fig = plot_pattern_ranges(full_patterns, labels=labels)
        st.plotly_chart(fig, width='stretch', key=f"{i}_fig")

        st.markdown("**Possibly undetected patterns** — select any that might be a pattern:")
        selected = []
        for j, pattern in enumerate(patterns):
            checked = _render_undetected_pattern_card(pattern, key=f"{i}_pattern_{j}")
            if checked:
                selected.append(pattern)

    if selected:
        st.success(f"{len(selected)} pattern(s) selected.")
        save_patterns.extend(selected)

    st.session_state.card_json["dataset_overview"]["patterns"] = save_patterns

def render_problems():
    """Placeholder for problem detection and visualization."""
    st.markdown("### Data Problems")

    if "problems_report" not in st.session_state:
        with st.spinner("Detecting data problems..."):
            st.session_state.problems_report = get_data_problems(
                llm_model="arcee-ai/trinity-large-preview:free",
                dataset_name=st.session_state.card_json["summary"]["dataset_name"],
                context={
                    "Context": st.session_state.card_json["summary"]["dataset_description"],
                    "Features": st.session_state.context_features
                    },
                logger=st.session_state.logger,
                report=st.session_state.report_str
            )

    for data_issue in st.session_state.problems_report["data_issues"]:
        st.markdown(f"- **{data_issue["data_issue"]}**: {data_issue["reasoning"]}")

def render_overview():

    desc = st.session_state.report.get_description().table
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
        pass

def render_features():
    st.markdown("### Feature Statistics")
    desc = st.session_state.report.get_description().variables
    df = st.session_state.current_df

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

def render_interactions():
    st.markdown("### Feature Interactions")

    numeric_cols = get_numeric_features(st.session_state.current_df)
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric features for interaction plots.")
        return

    c1, c2 = st.columns(2)
    feature1 = c1.selectbox("Feature 1", numeric_cols, index=0)
    feature2 = c2.selectbox("Feature 2", numeric_cols, index=1)

    fig = create_interactions_plot(st.session_state.current_df, feature1, feature2)
    st.plotly_chart(fig, width="stretch")

def render_correlations():
    st.markdown("### Correlations")
    fig = create_correlation_heatmap(st.session_state.report.get_description().correlations["auto"])
    st.pyplot(fig)
    plt.close(fig)

def render_missing_data():
    st.markdown("### Missing Data Analysis")
    df = st.session_state.current_df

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

def render_duplicate_rows():
    st.markdown("### Duplicate Rows Analysis")

    dupes = st.session_state.current_df[st.session_state.current_df.duplicated()]
    if dupes.empty:
        st.success("No duplicate rows found in this dataset.")
    else:
        st.warning(f"{len(dupes)} duplicate rows found.")
        st.dataframe(dupes, width="stretch")

def render_sample_data():
    st.markdown("### Sample Data")
    st.dataframe(st.session_state.current_df.head(10), width="stretch")

def _reset_dataset():
    state = st.session_state
    state.current_df = state.df.copy()
    state.changed = False
    handle_dataset_change()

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
