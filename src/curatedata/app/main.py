import sys
import json
import streamlit as st
import streamlit.components.v1 as components
import missingno as msno
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from pathlib import Path
from jsonschema import validate, ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.curatedata.utils.load_data import load_dataset
from src.curatedata.profiling.statistics import get_categorical_features, get_numeric_features
from src.curatedata.context_checking.context_pipeline import check_context_single_llm
from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.llm_pipeline.prompt_problems import get_data_problems
from src.curatedata.utils.helpers import load_config
from src.curatedata.dataset_documentation.data_card import DataCard

config = load_config()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Curate Data",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "page" not in st.session_state:
    st.session_state.page = "Data Profiling"

# ── Minimal styling ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #111; }
    [data-testid="stSidebar"] * { color: #ccc !important; }
    .block-container { padding-top: 1.5rem; }
    h1, h2, h3 { font-family: Georgia, serif; }
    .section-header {
        font-size: 0.65rem;
        letter-spacing: 0.25em;
        text-transform: uppercase;
        color: #888;
        margin-bottom: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_context_checking(context_checking_results: dict) -> str:
    found = {k: v for k, v in context_checking_results.items() if v["matching_rows"]}
    not_found = {k: v for k, v in context_checking_results.items() if not v["matching_rows"]}

    context_str = """<div style="display: flex; flex-direction: column; gap: 24px;">"""

    for group_title, group in [("Found Patterns", found), ("Not Found Patterns", not_found)]:
        if not group:
            continue
        context_str += f"""<h4 style="margin: 0;">{group_title}</h4>"""
        for pattern_desc, pattern_info in group.items():
            if pattern_info["occurrence"] == "COMMON":
                color = "#2ca24c"
            elif pattern_info["occurrence"] == "UNCOMMON":
                color = "#e6a23c"
            elif pattern_info["occurrence"] == "RARE":
                color = "#e83838"
            else:
                raise ValueError(f"Unknown occurrence type: {pattern_info['occurrence']}")
            context_str += """<div style="display: flex; align-items: center; gap: 20px;">"""
            context_str += f"""<div style="
                min-width: 120px;
                height: 120px;
                border: 4px solid {color};
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                color: {color};
                font-weight: bold;
                font-size: 20px;">
                {pattern_info["occurrence"]}
            </div>"""
            context_str += """<div style="display: flex; flex-direction: column; gap: 4px;">"""
            context_str += f"""<h3 style="margin: 0;">{pattern_desc}</h3>"""
            context_str += f"""<p style="margin: 0;">Count: {pattern_info["count"]}</p>"""
            context_str += f"""<p style="margin: 0;">Percentage: {round(pattern_info["percentage"], 2)}%</p>"""
            context_str += f"""<p style="margin: 0;">Features: {", ".join(pattern_info["features"])}</p>"""
            if pattern_info["matching_rows"]:
                headers = pattern_info["matching_rows"][0].keys()
                context_str += """<details style="margin-top: 6px;">"""
                context_str += """<summary style="cursor: pointer; font-weight: bold;">Matching Rows (up to 5)</summary>"""
                context_str += """<table style="border-collapse: collapse; margin-top: 6px; font-size: 13px;">"""
                context_str += "<tr>"
                for col in headers:
                    context_str += f"""<th style="border: 1px solid #555; padding: 4px 10px; text-align: left; background-color: #2a2a2a;">{col}</th>"""
                context_str += "</tr>"
                for row in pattern_info["matching_rows"]:
                    context_str += "<tr>"
                    for val in row.values():
                        context_str += f"""<td style="border: 1px solid #555; padding: 4px 10px;">{val}</td>"""
                    context_str += "</tr>"
                context_str += "</table>"
                context_str += "</details>"
            context_str += "</div>"
            context_str += "</div>"

    context_str += "</div>"
    return context_str

def render_patterns():
    """Placeholder for pattern detection and visualization."""
    st.markdown("### Data Patterns")

    if "context_report" not in st.session_state:
        with st.spinner("Checking data context..."):
            st.session_state.context_report = check_context_single_llm(
                                df=st.session_state.df,
                                dataset_name=st.session_state.dataset_name,
                                context={
                                    "Context": st.session_state.dataset_description,
                                    "Features": st.session_state.context_features
                                },
                                llm_model="openai/gpt-oss-120b:free",
                                logger=st.session_state.logger,
                                report=st.session_state.report_str
                            )

    st.markdown(_format_context_checking(st.session_state.context_report), unsafe_allow_html=True)

    return

def render_problems():
    """Placeholder for problem detection and visualization."""
    st.markdown("### Data Problems")

    if "problems_report" not in st.session_state:
        with st.spinner("Detecting data problems..."):
            st.session_state.problems_report = get_data_problems(
                                llm_model="openai/gpt-oss-120b:free",
                                dataset_name=st.session_state.dataset_name,
                                context={
                                    "Context": st.session_state.dataset_description,
                                    "Features": st.session_state.context_features
                                    },
                                logger=st.session_state.logger,
                                report=st.session_state.report_str
                            )

    for data_issue in st.session_state.problems_report["data_issues"]:
        st.markdown(f"- **{data_issue["data_issue"]}**: {data_issue["reasoning"]}")

    return

def render_overview():

    desc = st.session_state.report.get_description().table

    overview_data = {
        "Metric": ["Features", "Samples", "Missing Cells",
                   "Missing (%)", "Duplicate Rows", "Duplicate Rows (%)"],
        "Value": [
            desc["n_var"],
            desc["n"],
            desc["n_cells_missing"],
            round(desc["p_cells_missing"] * 100, 3),
            desc["n_duplicates"],
            round(desc["p_duplicates"], 3),
        ]
    }

    variable_data = {
        "Metric": ["Numeric Features", "Categorical Features"],
        "Value": [
            desc["types"]["Numeric"],
            desc["types"]["Categorical"]
        ]
    }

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

    for feature, stats in desc.items():
        st.markdown(f"#### {feature}")
        st.markdown(f"**Type**: {stats["type"]}")
        if stats["type"].lower() == "numeric":
            data_c1 = {
                "Metric": ["Distinct (%)", "Missing (%)",
                           "Infinite (%)", "Zeros (%)", "Negative (%)"],
                "Value": [f"{stats["n_distinct"]} ({round(stats["p_distinct"]*100, 3)} %)",
                          f"{stats["n_missing"]} ({round(stats["p_missing"]*100, 3)} %)",
                          f"{stats["n_infinite"]} ({round(stats["p_infinite"]*100, 3)} %)",
                          f"{stats["n_zeros"]} ({round(stats["p_zeros"]*100, 3)} %)",
                          f"{stats["n_negative"]} ({round(stats["p_negative"]*100, 3)} %)"]
            }

            data_c2 = {
                "Metric": ["Mean", "Std", "Min", "25%", "50%", "75%", "Max"],
                "Value": [round(stats["mean"], 3), round(stats["std"], 3), round(stats["min"], 3),
                          round(stats["25%"], 3), round(stats["50%"], 3), round(stats["75%"], 3),
                          round(stats["max"], 3)]
            }

            c1, c2, c3 = st.columns(3)

            c1.dataframe(data_c1, width="stretch", hide_index=True)
            c2.dataframe(data_c2, width="stretch", hide_index=True)

            fig = px.histogram(
                st.session_state.df,
                x=feature,
                nbins=20,
                title=f"Distribution of {feature}"
            ).update_layout(
                margin={"t": 30})\
                .update_xaxes(title=None)\
                .update_yaxes(title="Count")\
                .update_traces(marker_color="#2a2a2a", opacity=0.7)\
                .update_layout(showlegend=False)
            c3.plotly_chart(fig)

        else:
            data = {
                "Metric": ["Distinct (%)", "Missing (%)"],
                "Value": [f"{stats["n_distinct"]} ({round(stats["p_distinct"]*100, 3)} %)"]
            }

            c1, c2 = st.columns(2)

            c1.dataframe(data, width="stretch", hide_index=True)

            fig = px.histogram(
                st.session_state.df,
                x=feature,
                nbins=20,
                title=f"Distribution of {feature}"
            ).update_layout(
                margin={"t": 30})\
                .update_xaxes(title=None)\
                .update_yaxes(title="Count")\
                .update_traces(marker_color="#2a2a2a", opacity=0.7)\
                .update_layout(showlegend=False)
            c2.plotly_chart(fig)


def render_interactions():
    st.markdown("### Feature Interactions")

    numeric_cols = get_numeric_features(st.session_state.df)
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric features for interaction plots.")
        return

    c1, c2 = st.columns(2)
    feature1 = c1.selectbox("Feature 1", numeric_cols, index=0)
    feature2 = c2.selectbox("Feature 2", numeric_cols, index=1)

    fig = px.scatter(st.session_state.df, x=feature1, y=feature2, opacity=0.6,
                     title=f"{feature1} vs {feature2}")
    st.plotly_chart(fig, width="stretch")


def render_correlations():
    st.markdown("### Correlations")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(st.session_state.report.get_description().correlations["auto"],
                annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_missing_data():
    st.markdown("### Missing Data Analysis")

    if st.session_state.df.isnull().sum().sum() == 0:
        st.success("No missing data found in this dataset.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["Matrix", "Bar", "Heatmap", "Dendrogram"])

    def missingno_fig(plot_type: str):
        fig, ax = plt.subplots(figsize=(10, 4))
        if plot_type == "matrix":
            msno.matrix(st.session_state.df, ax=ax, fontsize=8)
        elif plot_type == "bar":
            msno.bar(st.session_state.df, ax=ax, fontsize=8)
        elif plot_type == "heatmap":
            msno.heatmap(st.session_state.df, ax=ax, fontsize=8)
        elif plot_type == "dendrogram":
            msno.dendrogram(st.session_state.df, ax=ax, fontsize=8)
        fig.tight_layout(pad=4.0)
        return fig

    with tab1:
        fig = missingno_fig("matrix")
        st.pyplot(fig)
        plt.close(fig)
    with tab2:
        fig = missingno_fig("bar")
        st.pyplot(fig)
        plt.close(fig)
    with tab3:
        fig = missingno_fig("heatmap")
        st.pyplot(fig)
        plt.close(fig)
    with tab4:
        fig = missingno_fig("dendrogram")
        st.pyplot(fig)
        plt.close(fig)

def render_duplicate_rows():
    st.markdown("### Duplicate Rows Analysis")

    dupes = st.session_state.df[st.session_state.df.duplicated()]
    if dupes.empty:
        st.success("No duplicate rows found in this dataset.")
    else:
        st.warning(f"{len(dupes)} duplicate rows found.")
        st.dataframe(dupes, width="stretch")

def render_sample_data():
    st.markdown("### Sample Data")
    st.dataframe(st.session_state.df.head(10), width="stretch")

@st.dialog("Comment and Save", width="small")
def comment_and_save_modal():
    comment = st.text_area(
        "Add a comment about this image:",
        placeholder="E.g. This images shows that missingness follows a clear trend..."
    )
    if st.button("✅ Save", width="stretch"):
        ########
        # TODO #
        ########
        print("Image saved with comment:", comment)
        st.success("Image and comment saved successfully!")
    if st.button("✖ Cancel", width="stretch"):
        pass

def render_visualisation():
    st.markdown("### Custom Visualisation")

    numeric_cols = get_numeric_features(st.session_state.df)
    categorical_cols = get_categorical_features(st.session_state.df)

    plot_type = st.selectbox("Plot Type", ["Scatter Plot", "Histogram", "Box Plot", "Bar Chart"])

    fig = None

    if plot_type == "Scatter Plot":
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", numeric_cols, index=0)
        y = c2.selectbox("Y", numeric_cols, index=min(1, len(numeric_cols) - 1))
        color = c3.selectbox("Color by", ["None"] + categorical_cols)
        fig = px.scatter(st.session_state.df, x=x, y=y,
                         color=color if color != "None" else None,
                         opacity=0.6)

    elif plot_type == "Histogram":
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", numeric_cols)
        color = c2.selectbox("Color by", ["None"] + categorical_cols)
        fig = px.histogram(st.session_state.df, x=col,
                           color=color if color != "None" else None,
                           nbins=20, barmode="overlay")

    elif plot_type == "Box Plot":
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", numeric_cols)
        group = c2.selectbox("Group by", ["None"] + categorical_cols)
        fig = px.box(st.session_state.df, y=col, x=group if group != "None" else None)

    elif plot_type == "Bar Chart":
        if not categorical_cols:
            st.warning("No categorical columns available for Bar Chart.")
            return
        col = st.selectbox("Column", categorical_cols)
        counts = st.session_state.df[col].value_counts().reset_index()
        counts.columns = [col, "Count"]
        fig = px.bar(counts, x=col, y="Count")

    if fig:
        st.plotly_chart(fig, width="stretch")

        if st.button("Comment and Save", width="stretch"):
            comment_and_save_modal()

def render_data_card():
    ### UPDATES ###

    # Load information
    desc = st.session_state.report.get_description().table
    variables_desc = st.session_state.report.get_description().variables

    # Summary
    st.session_state.card.update_summary({
                    "dataset_name": st.session_state.dataset_name,
                    "summary": st.session_state.dataset_description
                })
    
    # Authorship
    st.session_state.card.update_authorship({})

    # Dataset overview
    st.session_state.card.update_dataset_overview({
        "dataset_snapshot": {
            "size_of_dataset": f"{desc["memory_size"]} Bytes",
            "number_of_rows": str(desc["n"]),
            "number_of_features": str(desc["n_var"]),
            "number_of_classes": str(variables_desc[st.session_state.df.columns[-1]]["n_distinct"]) \
                                     if variables_desc[st.session_state.df.columns[-1]]["type"] in ["Categorical", "Binary"] \
                                     else "N/A",
            "missing_values_count": str(desc["n_cells_missing"]),
            "missing_values_percentage": str(round(desc["p_cells_missing"] * 100, 3)),
            "duplicate_rows_count": str(desc["n_duplicates"]),
            "duplicate_rows_percentage": str(round(desc["p_duplicates"], 3)),
        },
        "descriptive_statistics": {
            "features": {
                feature: {
                    "count": desc["n"] - stats["n_missing"],
                    "mean": round(stats["mean"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "std": round(stats["std"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "min": round(stats["min"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "25%": round(stats["25%"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "50%": round(stats["50%"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "75%": round(stats["75%"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "max": round(stats["max"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "mode": stats["value_counts_without_nan"].idxmax() if stats["type"].lower() in ["categorical", "binary"] else "N/A",
                }
                for feature, stats in variables_desc.items()
            }
        }
    })

    # 

    ### RENDERS ###
    st.session_state.card.render()
    rendered = st.session_state.card.compile_card()

    st.markdown("""
        <style>
            iframe {
                border-top: 2px solid #e0e0e0 !important;
                width: 100% !important;
            }
        </style>
    """, unsafe_allow_html=True)

    st.download_button(
        label="⬇ Export HTML",
        data=rendered,
        file_name=f"data_card_{st.session_state.dataset_name}.html",
        mime="text/html"
    )

    components.html(rendered, height=800, scrolling=True)

@st.dialog("📂 Load Dataset", width="large")
def upload_modal():
    uploaded = st.file_uploader(
        "Select a Dataset",
        type=["csv", "json", "jsonl", "dta", "tsv", "xlsx", "xls",
              "parquet", "hdf", "h5", "sas7bdat", "xpt", "pkl", "pickle"]
    )



    if uploaded:
        st.markdown("#### Example Context File (JSON)")
        st.markdown("""```json
{
    "Context": "This dataset contains information about ...",
    "Features": {
        "feature1": {
            "type": "Categorical",
            "description": "This feature represents ...",
            "categories": "cat1 - This category means ..., cat2 - This category means ..., cat3 - This category means ..."
        },
        "feature2": {
            "type": "Continuous Real",
            "description": "This feature represents ..."
        },
        ...
    }
}      
```""")

        context_file = st.file_uploader(
            "Select a Context File",
            type=["json"]
        )

        df = load_dataset(uploaded)

        context = {}
        if context_file:
            try:
                context = json.load(context_file)
                with open(
                        config["paths"]["schemas"]["context_validation"],
                        "r",
                        encoding="utf-8"
                    ) as f:
                    context_schema = json.load(f)
                validate(instance=context, schema=context_schema)
                st.success("Context file loaded successfully.")
                for key in df.columns:
                    col_context = context.get("Features", {}).get(key, {})
                    type_options = ["Categorical", "Binary",
                                    "Continuous Real", "Continuous Integer"]
                    default_type = col_context.get("type", "Categorical")
                    if f"{key}_type" not in st.session_state or \
                       st.session_state[f"{key}_type"] != default_type:
                        st.session_state[f"{key}_type"] = default_type
                    if col_context.get("description"):
                        st.session_state[f"{key}_desc"] = col_context.get("description", "")
                    if col_context.get("categories"):
                        st.session_state[f"{key}_cats"] = col_context.get("categories", "")
            except ValidationError as e:
                st.error(f"Invalid context file format: {e.message}")
                st.info(f"Problem located at: `{' → '.join(str(p) for p in e.absolute_path)}`" if e.absolute_path else "Problem at the root level.")
                context = {}
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
                context = {}

        dataset_description = st.text_area(
            "Description / Context",
            value=context.get("Context", ""),
            placeholder="Describe what this dataset contains..."
        )

        st.session_state.columns = {}
        for key in df.columns:
            st.session_state.columns[key] = {}
            st.markdown(f"- **{key}**:")

            type_options = ["Categorical", "Binary", "Continuous Real", "Continuous Integer"]

            st.session_state.columns[key]["type"] = st.selectbox(
                f"Type of {key}",
                type_options,
                key=f"{key}_type"
            )
            st.session_state.columns[key]["description"] = st.text_input(
                f"Description of {key}",
                placeholder=f"Describe what the {key} column represents...",
                key=f"{key}_desc"
            )
            if st.session_state.columns[key]["type"] == "Categorical" \
                or st.session_state.columns[key]["type"] == "Binary":
                st.session_state.columns[key]["categories"] = st.text_input(
                    f"Categories for {key} (comma separated)",
                    placeholder=f"List the categories for {key}, separated by commas and provide an explanation when needed, by separating with -",
                    key=f"{key}_cats"
                )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Confirm", width="stretch"):
            if uploaded:
                st.session_state.df = df
                st.session_state.dataset_name = Path(uploaded.name).stem
                st.session_state.pop("context_report", None)
                st.session_state.pop("problems_report", None)
                st.session_state.dataset_description = dataset_description
                st.session_state.report, st.session_state.report_str = get_ydataprofiling_report_summary(st.session_state.df)
                st.session_state.context_features = [
                    (
                        f"{key} -> {col['type']} ({col['description']} {{{col['categories']}}})"
                        if col["type"] in ["Categorical", "Binary"]
                        else
                        f"{key} -> {col['type']} ({col['description']})"
                    )
                    for key, col in st.session_state.columns.items()
                ]
                st.session_state.context_features = "; ".join(st.session_state.context_features)
                st.session_state.feature_context = str(st.session_state.columns)
                st.session_state.logger = RunLogger()
                st.session_state.card = DataCard(st.session_state.dataset_name)
                st.rerun()
            else:
                st.warning("Please upload a dataset first.")
    with col2:
        if st.button("✖ Cancel", width="stretch"):
            uploaded = None
            st.rerun()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Curate Data")
    st.markdown("Dataset Curation Framework")
    st.markdown("---")

    if st.button("📂 Load Dataset", width="stretch"):
        upload_modal()

    if "df" in st.session_state:
        st.markdown("---")
        st.markdown("### Navigate")
        page = st.radio(
            "Navigation",
            ["Data Profiling", "Visualisation", "Data Issues", "Data Card"],
            label_visibility="collapsed"
        )
    else:
        page = None

# ── Main area ─────────────────────────────────────────────────────────────────

if "df" not in st.session_state:
    st.markdown("")
    st.markdown(
        "<h1 style='text-align:center;'>Curate Data</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='text-align:center; color:#888; font-size:0.8rem; letter-spacing:0.2em; text-transform:uppercase;'>Upload a dataset to begin</p>",
        unsafe_allow_html=True
    )

else:
    # ── Page routing ──────────────────────────────────────────────
    if page == "Data Profiling":
        st.title("Data Profiling")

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

    elif page == "Visualisation":
        st.title("Visualisation")
        render_visualisation()

    elif page == "Data Issues":
        st.title("Data Issues")

    elif page == "Data Card":
        render_data_card()
