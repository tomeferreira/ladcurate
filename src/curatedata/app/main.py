import sys
import json
import streamlit as st
import pandas as pd
import missingno as msno
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from io import BytesIO
from pathlib import Path
from jsonschema import validate, ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.curatedata.utils.load_data import load_dataset
from src.curatedata.profiling.statistics import fetch_statistics, get_categorical_features, get_numeric_features
from src.curatedata.context_checking.context_pipeline import check_context_single_llm
from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.llm_pipeline.prompt_problems import get_data_problems
from src.curatedata.utils.helpers import load_config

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
    context_str = """<div style="display: flex; flex-direction: column; gap: 24px;">"""
    
    for pattern_desc, pattern_info in context_checking_results.items():
        if pattern_info["occurrence"] == "COMMON":
            color = "#2ca24c"
        elif pattern_info["occurrence"] == "UNCOMMON":
            color = "#e6a23c"
        elif pattern_info["occurrence"] == "RARE":
            color = "#e83838"
        else:
            raise ValueError(f"Unknown occurrence type: {pattern_info["occurrence"]}")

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

    with st.spinner("Checking data context..."):
        context_report = check_context_single_llm(
                            st.session_state.df,
                            st.session_state.dataset_name,
                            st.session_state.context_features,
                            logger=st.session_state.logger,
                            report=st.session_state.report
                        )

    st.markdown(_format_context_checking(context_report), unsafe_allow_html=True)

    return

def render_problems():
    """Placeholder for problem detection and visualization."""
    st.markdown("### Data Problems")

    with st.spinner("Detecting data problems..."):
        problems_report = get_data_problems(
                            llm_model="openai/gpt-oss-120b:free",
                            dataset_name=st.session_state.dataset_name,
                            logger=st.session_state.logger,
                            report=st.session_state.report
                        )

    for data_issue in problems_report["data_issues"]:
        st.markdown(f"- **{data_issue["data_issue"]}**: {data_issue["reasoning"]}")

    return

def render_overview():
    st.markdown("### Dataset Overview")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Features", st.session_state.statistics.n_features)
    c2.metric("Samples", st.session_state.statistics.n_rows)
    c3.metric("Missing Cells", st.session_state.statistics.missing_values_count)
    c4.metric("Missing (%)", round(st.session_state.statistics.missing_values_percentage,3))
    c5.metric("Duplicate Rows", st.session_state.statistics.duplicate_rows_count)
    c6.metric("Duplicate Rows (%)", round(st.session_state.statistics.duplicate_rows_percentage,3))

def render_features():
    st.markdown("### Feature Statistics")

    feature_data: dict = {}
    for feature, ftype in st.session_state.statistics.feature_types.items():
        feature_data[feature] = {
            "type": ftype,
            "missing_count": st.session_state.statistics.missing_values_count_per_feature[feature],
            "missing_percentage": round(st.session_state.statistics.missing_values_percentage_per_feature[feature], 2),
        }

    if st.session_state.statistics.numeric_summary is not None:
        for feature, summary in st.session_state.statistics.numeric_summary.items():
            feature_data[feature].update({
                "mean": round(summary["mean"], 3),
                "std":  round(summary["std"],  3),
                "min":  round(summary["min"],  3),
                "25%":  round(summary["25%"],  3),
                "50%":  round(summary["50%"],  3),
                "75%":  round(summary["75%"],  3),
                "max":  round(summary["max"],  3),
            })

    if st.session_state.statistics.categorical_summary is not None:
        for feature, summary in st.session_state.statistics.categorical_summary.items():
            feature_data[feature].update({
                "Mode":     summary["Mode"],
                "Distinct": summary["Distinct"],
            })

    for feature, data in feature_data.items():
        st.markdown(f"#### {feature} ({data["type"]})")
        st.markdown(f"- Missing: {data["missing_count"]} ({data["missing_percentage"]}%)")
        if data["type"] == "numeric":
            st.markdown(f"- Mean: {data["mean"]}")
            st.markdown(f"- Std: {data["std"]}")
            st.markdown(f"- Min: {data["min"]}")
            st.markdown(f"- 25%: {data["25%"]}")
            st.markdown(f"- 50%: {data["50%"]}")
            st.markdown(f"- 75%: {data["75%"]}")
            st.markdown(f"- Max: {data["max"]}")
        elif data["type"] == "categorical":
            st.markdown(f"- Mode: {data["Mode"]}")
            st.markdown(f"- Distinct Values: {data["Distinct"]}")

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
    st.markdown("### Correlation Matrix")

    numeric_cols = get_numeric_features(st.session_state.df)
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric features for correlation.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(st.session_state.df[numeric_cols].corr(), annot=True, cmap="coolwarm",
                fmt=".2f", linewidths=0.5, ax=ax)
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
    comment = st.text_area("Add a comment about this image:", placeholder="E.g. This images shows that missingness follows a clear trend...")
    if st.button("✅ Save", use_container_width=True):
        ########
        # TODO #
        ########
        print("Image saved with comment:", comment)
        st.success("Image and comment saved successfully!")
        st.rerun()
    if st.button("✖ Cancel", use_container_width=True):
        st.rerun()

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

        # ── Export button ─────────────────────────────────────────
        buf = BytesIO()
        fig.write_image(buf, format="png", scale=2)
        st.download_button(
            label="Download Plot",
            data=buf.getvalue(),
            file_name="plot.png",
            mime="image/png"
        )

        if st.button("Comment and Save", use_container_width=True):
            comment_and_save_modal()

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
                with open(config["paths"]["schemas"]["context_validation"], "r", encoding="utf-8") as f:
                    context_schema = json.load(f)
                validate(instance=context, schema=context_schema)
                st.success("Context file loaded successfully.")
                for key in df.columns:
                    col_context = context.get("Features", {}).get(key, {})
                    type_options = ["Categorical", "Binary", "Continuous Real", "Continuous Integer"]
                    default_type = col_context.get("type", "Categorical")
                    if f"{key}_type" not in st.session_state or st.session_state[f"{key}_type"] != default_type:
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
        if st.button("✅ Confirm", use_container_width=True):
            if uploaded:
                st.session_state.df = df
                st.session_state.dataset_name = Path(uploaded.name).stem
                st.session_state.dataset_description = dataset_description
                st.session_state.statistics = fetch_statistics(st.session_state.df)
                st.session_state.report = get_ydataprofiling_report_summary(st.session_state.df)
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
                st.rerun()
            else:
                st.warning("Please upload a dataset first.")
    with col2:
        if st.button("✖ Cancel", use_container_width=True):
            uploaded = None
            st.rerun()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Curate Data")
    st.markdown("Dataset Curation Framework")
    st.markdown("---")

    if st.button("📂 Load Dataset", use_container_width=True):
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
        "<h1 style='text-align:center; font-family: Georgia, serif; font-weight: 300;'>Curate Data</h1>",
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

        overview_tab, problems_tab, patterns_tab, feature_tab, interactions_tab, corr_tab, md_tab, dr_tab, sample_tab = st.tabs([
            "Overview", "Problems", "Patterns", "Features", "Interactions", "Correlations", "Missing Data", "Duplicate Rows", "Sample Data"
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
        st.title("Data Card")
