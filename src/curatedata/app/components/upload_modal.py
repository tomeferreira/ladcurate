import streamlit as st
import json
from jsonschema import validate, ValidationError
from pathlib import Path

from src.curatedata.app.helpers import handle_dataset_change

from src.curatedata.utils.load_data import load_dataset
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

    state = st.session_state

    if uploaded:
        st.markdown("#### Example Context File (JSON)")
        st.markdown(
            "```json\n"
            "{\n"
            "    \"Context\": \"This dataset contains information about ...\",\n"
            "    \"Features\": {\n"
            "        \"feature1\": {\n"
            "            \"type\": \"Categorical\",\n"
            "            \"description\": \"This feature represents ...\",\n"
            "            \"categories\": \"cat1 - This category means ..., "
            "cat2 - This category means ..., cat3 - This category means ...\"\n"
            "        },\n"
            "        \"feature2\": {\n"
            "            \"type\": \"Continuous Real\",\n"
            "            \"description\": \"This feature represents ...\"\n"
            "        }\n"
            "        ...\n"
            "    }\n"
            "}\n"
            "```"
        )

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
                    if f"{key}_type" not in state or \
                       state[f"{key}_type"] != default_type:
                        state[f"{key}_type"] = default_type
                    if col_context.get("description"):
                        state[f"{key}_desc"] = col_context.get("description", "")
                    if col_context.get("categories"):
                        state[f"{key}_cats"] = col_context.get("categories", "")
            except ValidationError as e:
                st.error(f"Invalid context file format: {e.message}")
                st.info(f"Problem located at: `{' → '.join(str(p) for p in e.absolute_path)}`" \
                        if e.absolute_path else "Problem at the root level.")
                context = {}
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
                context = {}

        dataset_description = st.text_area(
            "Description / Context",
            value=context.get("Context", ""),
            placeholder="Describe what this dataset contains..."
        )

        state.columns = {}
        for key in df.columns:
            state.columns[key] = {}
            st.markdown(f"- **{key}**:")

            type_options = ["Categorical", "Binary", "Continuous Real", "Continuous Integer"]

            state.columns[key]["type"] = st.selectbox(
                f"Type of {key}",
                type_options,
                key=f"{key}_type"
            )
            state.columns[key]["description"] = st.text_input(
                f"Description of {key}",
                placeholder=f"Describe what the {key} column represents...",
                key=f"{key}_desc"
            )
            if state.columns[key]["type"] == "Categorical" \
                or state.columns[key]["type"] == "Binary":
                state.columns[key]["categories"] = st.text_input(
                    f"Categories for {key} (comma separated)",
                    placeholder=f"List the categories for {key}, separated by commas " +
                    "and provide an explanation when needed, by separating with -",
                    key=f"{key}_cats"
                )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Confirm", width="stretch"):
            if uploaded:
                state.df = df
                state.current_df = df.copy()
                state.operation_df = df.copy()
                state.pop("card_json", None)
                _init_card_json()
                state.card_json["summary"]["dataset_name"] = Path(uploaded.name).stem
                state.card_json["summary"]["dataset_description"] = dataset_description
                context_features = [
                    (
                        f"{key} -> {col['type']} ({col['description']} {{{col['categories']}}})"
                        if col["type"] in ["Categorical", "Binary"]
                        else
                        f"{key} -> {col['type']} ({col['description']})"
                    )
                    for key, col in state.columns.items()
                ]
                state.context_features = "; ".join(context_features)
                state.feature_context = str(state.columns)
                state.logger = RunLogger()
                state.card = DataCard(
                    state.card_json["summary"]["dataset_name"],
                    save_path=f"src/curatedata/logs/{state.logger.get_run_id()}" +
                    "/card_filler/data_card"
                )
                state.page = "Data Profiling"
                handle_dataset_change()
            else:
                st.warning("Please upload a dataset first.")
    with col2:
        if st.button("✖ Cancel", width="stretch"):
            uploaded = None
            st.rerun()
