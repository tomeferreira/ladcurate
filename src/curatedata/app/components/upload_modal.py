import streamlit as st
import json
import logging
from jsonschema import validate, ValidationError
from pathlib import Path

from src.curatedata.app.helpers import handle_dataset_change
from src.curatedata.utils.load_data import load_dataset
from src.curatedata.documentation.data_card import DataCard
from src.curatedata.utils.helpers import load_config

config = load_config()
log = logging.getLogger("streamlit_app")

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
        log.info("[Uploading] Dataset uploaded: %s.", uploaded.name)
        st.markdown("#### Example Context File (JSON)")
        st.markdown(
            "```json\n"
            "{\n"
            "    \"Context\": \"This dataset contains information about ...\",\n"
            "    \"Features\": {\n"
            "        \"feature1\": {\n"
            "            \"type\": \"Categorical\",\n"
            "            \"description\": \"This feature represents ...\",\n"
            "            \"categories\": \"cat1 - This category means ...\", "
            "cat2 - This category means ..., cat3 - This category means ...\",\n"
            "            \"is_target\": true\n"
            "        },\n"
            "        \"feature2\": {\n"
            "            \"type\": \"Continuous Real\",\n"
            "            \"description\": \"This feature represents ...\",\n"
            "            \"is_target\": false\n"
            "        }\n"
            "        ...\n"
            "    }\n"
            "}\n"
            "```"
        )
        st.warning(
            "There can only be one target variable. If multiple features are marked as target, "
            "the first one will be used as the target and the others will be treated as regular "
            "features. If no feature is marked as target, the system will choose the last feature "
            "as the target variable by default."
            )

        context_file = st.file_uploader(
            "Select a Context File",
            type=["json"]
        )

        df = load_dataset(uploaded)
        log.info("[Uploading] Dataset loaded into DataFrame with shape: %s.", str(df.shape))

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
                    if col_context.get("is_target") is True and "target_column" not in state:
                        state.target_column = key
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

        columns = {}
        for key in df.columns:
            columns[key] = {}
            st.markdown(f"- **{key}**:")

            type_options = ["Categorical", "Binary", "Continuous Real", "Continuous Integer"]

            columns[key]["type"] = st.selectbox(
                f"Type of {key}",
                type_options,
                key=f"{key}_type"
            )
            columns[key]["description"] = st.text_input(
                f"Description of {key}",
                placeholder=f"Describe what the {key} column represents...",
                key=f"{key}_desc"
            )
            if columns[key]["type"] == "Categorical" \
                or columns[key]["type"] == "Binary":
                columns[key]["categories"] = st.text_input(
                    f"Categories for {key} (comma separated)",
                    placeholder=f"List the categories for {key}, separated by commas " +
                    "and provide an explanation when needed, by separating with -",
                    key=f"{key}_cats"
                )
            columns[key]["is_target"] = st.checkbox(
                f"Is {key} the target variable?",
                key=f"{key}_target",
                value=context.get("Features", {}).get(key, {}).get("is_target", False) or state.get("target_column", None) == key
            )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Confirm", width="stretch"):
            if uploaded:

                log.info(
                    "[Uploading] Confirming dataset upload and context information for: %s.",
                    uploaded.name
                )

                state.logger.set_active_dataset(uploaded.getvalue(), Path(uploaded.name).stem)
                state.logger.save_dataset_version(
                    df = df,
                    label = "Initial Version"
                )

                state.df = df
                state.target_column = None
                for key in df.columns:
                    if columns[key].get("is_target"):
                        state.target_column = key
                        break
                if state.target_column is None:
                    state.target_column = df.columns[-1]
                state.pop("card_json", None)
                state.pop("llm_patterns", None)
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
                    for key, col in columns.items()
                ]
                state.columns = columns
                state.context_features = "; ".join(context_features)
                state.card = DataCard(
                    state.card_json["summary"]["dataset_name"],
                    save_path=state.logger.get_current_dataset_save_dir(),
                )
                state.page = "Data Profiling"

                log.info("[Uploading] Dataset and context upload confirmed.")

                handle_dataset_change(dataset_changed=False)
            else:
                st.warning("Please upload a dataset first.")
    with col2:
        if st.button("✖ Cancel", width="stretch"):
            uploaded = None
            st.rerun()
