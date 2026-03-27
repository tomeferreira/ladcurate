import streamlit as st
import json
from jsonschema import validate, ValidationError
from pathlib import Path
from src.curatedata.utils.load_data import load_dataset
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.documentation.data_card import DataCard
from src.curatedata.utils.helpers import load_config

config = load_config()

def _init_card_json():
    if "card_json" not in st.session_state:
        with open(config["paths"]["templates"]["card_json"], "r", encoding="utf-8") as f:
            st.session_state.card_json = json.load(f)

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
                        config["paths"]["schemas"]["context"],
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
                st.session_state.original_df = df.copy()
                st.session_state.pop("context_report", None)
                st.session_state.pop("llm_patterns", None)
                st.session_state.pop("undetected_patterns", None)
                st.session_state.pop("problems_report", None)
                st.session_state.pop("card_json", None)
                _init_card_json()
                st.session_state.card_json["summary"]["dataset_name"] = Path(uploaded.name).stem
                st.session_state.card_json["summary"]["dataset_description"] = dataset_description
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
                st.session_state.card = DataCard(st.session_state.card_json["summary"]["dataset_name"], save_path=f"src/curatedata/logs/{st.session_state.logger.get_run_id()}/card_filler/data_card")
                st.rerun()
            else:
                st.warning("Please upload a dataset first.")
    with col2:
        if st.button("✖ Cancel", width="stretch"):
            uploaded = None
            st.rerun()
