import streamlit as st
import pandas as pd
import copy
import json
import io
import datetime as dt
import numpy as np
from typeguard import typechecked

from src.curatedata.llm.create_samples import create_samples
from src.curatedata.llm.prompt_context import get_context_patterns
from src.curatedata.llm.search_patterns import search_patterns_in_dataset
from src.curatedata.utils.helpers import load_config, get_correlation_alerts
from src.curatedata.llm.helpers import search_pattern_helper
from src.curatedata.documentation.data_card import DataCard
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.app.components.patterns import get_patterns_html

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if obj is pd.NA or (isinstance(obj, float) and pd.isna(obj)):
            return None
        return super().default(obj)

def to_native(x):
    if isinstance(x, np.generic):
        return x.item()
    return x

config = load_config()

def get_patterns(
        dataset_name: str,
        context: dict,
        ):
    """
    Function to get patterns from the LLM based on the dataset name and context.
    """
    return get_context_patterns(
        llm_model=config["llm_agents"]["pattern"],
        dataset_name=dataset_name,
        context=context,
        path="patterns.json",
        logger=st.session_state.central_node.state["general_logger"]
    )

def import_env():
    """
    Function to import a previously exported environment from a JSON file.
    """
    sub_col1, sub_col2 = st.columns([0.5, 0.5])
    with sub_col1:
        st.file_uploader(
            "Import environment",
            type=["json"],
            key="env_importer",
            help="Upload a JSON file containing a previously exported environment.",
            width="stretch"
        )
    with sub_col2:
        st.write("")
        st.write("")
        if st.button("Import environment", type="secondary", width="stretch"):
            if "env_importer" in st.session_state and st.session_state.env_importer is not None:
                try:
                    uploaded_file = st.session_state.env_importer
                    dictionary = json.load(uploaded_file)
                    st.session_state.central_node.from_dict(dictionary)
                    st.success("Environment imported successfully!")
                except Exception as e:
                    st.error(f"Failed to import environment: {str(e)}")
            else:
                st.error("Please upload a valid JSON file containing a "
                         "previously exported environment.")

def export_env():
    """
    Function to export the current state of the environment as a JSON file.
    """
    st.download_button(
        label="Export environment",
        data=json.dumps(st.session_state.central_node.to_dict(), indent=4).encode("utf-8"),
        file_name="federated_env.json",
        mime="application/json",
        type="primary",
        width='stretch'
    )

@st.dialog(title="Generate extra patterns with LLM", width="large")
def generate_extra_patterns():
    if "new_patterns" not in st.session_state:
        with st.spinner("Generating extra patterns with LLM..."):
            st.session_state.new_patterns = get_patterns(
                dataset_name=st.session_state.central_node.state["dataset_name"],
                context={
                    "Context": st.session_state.central_node.state["context"],
                    "Features": st.session_state.central_node.state["context_features"]
                }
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
            if "llm_patterns" not in st.session_state.central_node.state:
                st.session_state.central_node.state["llm_patterns"] = {"patterns": []}
            last_p_id = max(
                [
                    p.get("id", -1) for p in \
                    st.session_state.central_node.state["llm_patterns"]["patterns"]
                ],
                default=-1
            )
            for i, pattern in enumerate(st.session_state.new_patterns["patterns"]):
                pattern["id"] = last_p_id + i + 1
            st.session_state.central_node.state["llm_patterns"]["patterns"].extend(
                st.session_state.new_patterns["patterns"]
            )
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

class LocalNode:
    """
    Represents a local node in the federated simulation.
    The state is used as session_state for the streamlit frontend.
    """

    @typechecked
    def __init__(self, node_id: int, parent):
        self.name = f"Local Node {node_id + 1}"
        self.id = node_id
        self.state = {}
        self.state["patterns"] = {}
        self.state["patterns"]["patterns"] = []
        self.parent = parent

    ### Methods to check on node

    def is_setup(self):
        return self.state.get("is_setup", False)

    ### Methods to get values from object

    def get_name(self):
        return self.name

    def get_id(self):
        return self.id

    ### Methods to update values in object

    @typechecked
    def set_name(self, name: str):
        self.name = name

    def add_notification(self, notification: dict):
        if "notifications" not in self.state:
            self.state["notifications"] = []
        self.state["notifications"].append(notification)

    ### Methods to get patterns for the local node

    def get_patterns_report(self):
        if "patterns" in self.state and self.state["patterns"].get("patterns") \
          and self.state.get("dataset") is not None:
            self.state["context_report"] = search_patterns_in_dataset(
                patterns=self.state["patterns"]["patterns"],
                dataset=copy.deepcopy(self.state["dataset"])
            )
        return self.state.get("context_report", None)

    def get_undetected_patterns(self):
        undetected_patterns = []
        if "undetected_patterns" in self.state:
            undetected_patterns = self.state["undetected_patterns"]
        return self.name, copy.deepcopy(undetected_patterns) if undetected_patterns else None

    ### Method to update shared fields for the local node

    @typechecked
    def update_shared(
            self,
            dataset_name:str ,
            context: str,
            context_features: str,
            columns: dict
        ):
        self.state["dataset_name"] = dataset_name
        self.state["card_json"]["summary"]["dataset_name"] = dataset_name
        self.state["context"] = context
        self.state["card_json"]["summary"]["dataset_description"] = context
        self.state["context_features"] = context_features
        self.state["columns"] = columns

    def send_patterns_to_central_node(self):
        if "patterns" in self.state:
            self.parent.send_patterns_from_subnode_to_central(
                self.state["patterns"]["patterns"], self.name
            )

    ### Methods for data generation

    @typechecked
    def get_samples_from_neighbouring_nodes(self, pattern: dict, num_samples: int):
        return self.parent.get_samples_from_neighbouring_nodes(
            pattern,
            num_samples,
            self
        )

    @typechecked
    def generate_samples(self, pattern: dict, num_samples: int):
        return self.parent.generate_samples_for_local_node(
            pattern,
            num_samples
        )

    @typechecked
    def get_samples(self, pattern: dict):
        mask = search_pattern_helper(pattern, self.state["dataset"])

        df_occurrence = self.state["dataset"][mask]

        return df_occurrence

    ### Information gathering methods

    def get_stats(self):
        return {
            "variables": self.state.get("sensitive_report", None).variables,
            "correlations": self.state.get("sensitive_report", None).correlations
        }

    def get_sensitive_report(self):
        return self.state.get("sensitive_report_str", None)

    ### Methods to export / import

    def to_dict(self):
        dictionary = {
            "name": self.name,
            "id": self.id,
            "state": copy.deepcopy(self.state)
        }
        dictionary["state"].pop("logger", None)
        dictionary["state"].pop("card", None)
        dictionary["state"].pop("report", None)
        dictionary["state"].pop("sensitive_report", None)
        dictionary["state"].pop("card_filler_agent", None)
        dictionary["state"].pop("agent_messages", None)
        dataset = dictionary["state"].get("dataset")
        dictionary["state"]["dataset"] = dataset.to_dict(orient="records") \
                                         if dataset is not None else None
        return dictionary

    @typechecked
    def from_dict(self, data: dict):
        self.name = data["name"]
        self.id = data["id"]
        self.state = data["state"]
        self.state["dataset"] = pd.DataFrame(
            self.state["dataset"]
        ) if self.state["dataset"] is not None else None

class RegionalNode:
    """
    Represents a regional node in the federated simulation.
    It can have multiple local nodes associated with it.
    The state is used as session_state for the streamlit frontend.
    """
    @typechecked
    def __init__(self, node_id: int, parent):
        self.name = f"Regional Node {node_id + 1}"
        self.id = node_id
        self.state = {}
        self.local_nodes = []
        self.parent = parent

    ### Method to get environment structure

    def get_environment_structure(self):
        structure = ""
        for local_node in self.local_nodes:
            structure += f" - {local_node.get_name()}\n"
        return structure

    def get_environment_structure_dict(self):
        structure = []
        for local_node in self.local_nodes:
            structure.append(local_node.get_name())
        return structure

    ### Methods to get values from object

    def get_name(self):
        return self.name

    def get_id(self):
        return self.id

    ### Methods to update values in object

    @typechecked
    def set_name(self, name: str):
        self.name = name

    def send_notification_to_all_nodes(self, notification: dict):
        for local_node in self.local_nodes:
            local_node.add_notification(notification)

    def add_notification(self, node_name: str, notification: dict):
        for local_node in self.local_nodes:
            if local_node.get_name() == node_name:
                local_node.add_notification(notification)
                break

    ### Methods to manage local nodes

    def add_local_node(self):
        new_node = LocalNode(len(self.local_nodes), self)
        new_node.state["dataset_name"] = self.state.get("dataset_name", "")
        new_node.state["context"] = self.state.get("context", "")
        new_node.state["context_features"] = self.state.get("context_features", [])
        new_node.state["columns"] = self.state.get("columns", {})
        new_node.state["logger"] = self.parent.state["logger"].create_node_logger(
            node_id=f"reg_{self.id}_local_{new_node.id}"
        )
        self.local_nodes.append(
            new_node
        )

    @typechecked
    def remove_local_node(self, node_id: int):
        self.local_nodes = [node for node in self.local_nodes if node.id != node_id]

    def get_local_nodes(self):
        return self.local_nodes

    ### Methods to get patterns for the local nodes in the regional node

    def get_patterns_report(self):
        patterns = {}
        for local_node in self.local_nodes:
            if local_node.is_setup():
                patterns[local_node.get_name()] = local_node.get_patterns_report()
        return patterns

    def get_undetected_patterns(self):
        undetected_patterns = {}
        for local_node in self.local_nodes:
            name, undetected_patterns_local = local_node.get_undetected_patterns()
            if undetected_patterns_local is not None:
                undetected_patterns[name] = undetected_patterns_local
        return self.name, undetected_patterns

    ### Method to update shared fields for the local nodes in the regional node

    @typechecked
    def update_shared(
            self,
            dataset_name:str ,
            context: str,
            context_features: str,
            columns: list
        ):
        self.state["dataset_name"] = dataset_name
        self.state["context"] = context
        self.state["context_features"] = context_features
        self.state["columns"] = {
            col["name"]: {
                "type": col["type"],
                "description": col["description"],
                "categories": col["categories"]
                if col["type"] in ["Categorical", "Binary"] else None
            }
            for col in columns
        }
        for local_node in self.local_nodes:
            local_node.update_shared(
                dataset_name=dataset_name,
                context=context,
                context_features=context_features,
                columns=copy.deepcopy(self.state["columns"])
            )

    def send_patterns_from_subnode_to_central(self, patterns: list, origin_node: str = ""):
        self.parent.receive_patterns_from_subnode(patterns, f"{self.name} - {origin_node}")

    ### Methods for data generation

    @typechecked
    def get_samples_from_neighbouring_nodes(self, pattern: dict, num_samples: int, caller_node):
        samples = pd.DataFrame()
        for local_node in self.local_nodes:
            if local_node.get_name() != caller_node.name:
                report = local_node.get_patterns_report()
                if report is None:
                    continue
                pattern_info = next(
                    (
                        p
                        for p in report
                        if p["description"] == pattern["description"]
                    ),
                    None
                )
                if pattern_info and pattern_info["count"] > 0:
                    self.parent.state["general_logger"].log.info(
                        f"Found samples in {local_node.get_name()}. "
                        f"Adding to generation pool for {caller_node.name} in {self.name}."
                    )
                    samples = pd.concat(
                        [samples, local_node.get_samples(pattern)],
                        ignore_index=True
                    )
        if len(samples) > num_samples:
            self.parent.state["general_logger"].log.info(
                f"Found more samples than needed for {caller_node.name} in {self.name}. "
                f"Requested: {num_samples}, Available: {len(samples)}. "
                f"Randomly sampling {num_samples} from available samples."
            )
            samples = samples.sample(num_samples)
        return samples

    @typechecked
    def generate_samples_for_local_node(self, pattern: dict, num_samples: int):
        synth_samples = self.parent.generate_samples_for_local_node(
            pattern,
            self,
            num_samples
        )
        return synth_samples

    @typechecked
    def get_sample_stats_for_pattern(self, pattern: dict):
        stats = {}
        samples = pd.DataFrame()
        for local_node in self.local_nodes:
            samples = pd.concat([samples, local_node.get_samples(pattern)], ignore_index=True)

        if len(samples) < 30:
            self.parent.state["general_logger"].log.info(
                "Not enough samples to calculate statistics "
                f"for pattern '{pattern['description']}' in "
                f"{self.name}. Available samples: {len(samples)}"
            )
        else:
            features = self.state["columns"].keys()
            numeric_features = [
                name for name, info in self.state["columns"].items() \
                if info["type"] in ["Continuous Integer", "Continuous Real"]
            ]
            for feature in features:
                if feature in samples.columns:
                    if feature in numeric_features:
                        stats[feature] = {
                            "min": samples[feature].min(),
                            "max": samples[feature].max(),
                            "mean": samples[feature].mean(),
                            "median": samples[feature].median(),
                            "std": samples[feature].std(),
                            "q25": samples[feature].quantile(0.25),
                            "q75": samples[feature].quantile(0.75),
                            "skew": float(samples[feature].skew()) if not pd.isna(samples[feature].skew()) else None,
                            "null_count": samples[feature].isna().sum()
                        }
                    else:
                        col = samples[feature]
                        non_null = col.dropna()
                        v_counts_pct = {
                            str(k): round(float(v) / len(non_null) * 100, 1)
                            for k, v in non_null.value_counts().to_dict().items()
                        }
                        stats[feature] = {
                            "categories": [x.item() if hasattr(x, 'item') else x for x in col.unique().tolist()],
                            "value_counts_pct": v_counts_pct,
                            "null_count": int(col.isna().sum())
                        }
            ydata_report, _ = get_ydataprofiling_report_summary(
                df=samples,
                schema={
                    key: "categorical" if col["type"] in ["Categorical", "Binary"]
                        else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                        else "unsupported"
                    for key, col in self.state["columns"].items()
                },
                sensitive=True
            )
            correlation_matrix = ydata_report.get_description().correlations["auto"]
            corr_alerts = get_correlation_alerts(correlation_matrix, threshold=0.1)
            stats["correlation_alerts"] = corr_alerts
        return stats

    ### Method to get stats for a node

    def get_stats_for_nodes(self):
        stats_report = {}
        for local_node in self.local_nodes:
            stats_report[local_node.get_name()] = local_node.get_stats()
        return stats_report

    def get_stats_for_node(self, local_name: str):
        for local_node in self.local_nodes:
            if local_node.get_name() == local_name:
                return local_node.get_sensitive_report()

    ### Methods to export / import

    def to_dict(self):
        return {
            "name": self.name,
            "id": self.id,
            "state": copy.deepcopy(self.state),
            "local_nodes": [node.to_dict() for node in self.local_nodes]
        }

    @typechecked
    def from_dict(self, data: dict):
        self.name = data["name"]
        self.id = data["id"]
        self.state = data["state"]
        self.local_nodes = []
        for node_data in data.get("local_nodes", []):
            node = LocalNode(node_data["id"], self)
            node.from_dict(node_data)
            node.state["logger"] = self.parent.state["logger"].create_node_logger(
                node_id=f"reg_{self.id}_local_{node.id}"
            )
            if node.state.get("dataset") is not None:
                buffer = io.BytesIO()
                node.state["dataset"].to_parquet(buffer, index=False)
                buffer.seek(0)
                bytes_data = buffer.getvalue()
                node.state["logger"].set_active_dataset(
                    bytes_data,
                    node.state["card_json"]["summary"]["dataset_name"]
                )
                node.state["logger"].save_dataset_version(
                    df = node.state["dataset"],
                    label = "Initial Version"
                )
                node.state["card"] = DataCard(
                    dataset_name=node.state["card_json"]["summary"]["dataset_name"],
                    save_path=node.state["logger"].get_current_dataset_save_dir()
                )
                report, node.state["report_str"] = get_ydataprofiling_report_summary(
                    node.state["dataset"],
                    schema = {
                        key: "categorical" if col["type"] in ["Categorical", "Binary"]
                            else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                            else "unsupported"
                        for key, col in node.state["columns"].items()
                    }
                )
                node.state["report"] = report.get_description()
                sensitive_report, node.state["sensitive_report_str"] = get_ydataprofiling_report_summary(
                    node.state["dataset"],
                    schema = {
                        key: "categorical" if col["type"] in ["Categorical", "Binary"]
                            else "numeric" if col["type"] in ["Continuous Integer", "Continuous Real"]
                            else "unsupported"
                        for key, col in node.state["columns"].items()
                    },
                    sensitive=True
                )
                node.state["sensitive_report"] = sensitive_report.get_description()
                node.state["logger"].log_step_json_report(
                    step = "reports",
                    report = {
                        "report": node.state["report"].__dict__,
                        "report_str": node.state["report_str"],
                        "sensitive_report": node.state["sensitive_report"].__dict__,
                        "sensitive_report_str": node.state["sensitive_report_str"]
                    }
                )
                node.state["is_setup"] = True
            self.local_nodes.append(node)

class CentralNode:
    """
    Represents the central node in the federated simulation.
    It can have multiple regional nodes associated with it.
    The state is used as session_state for the streamlit frontend.
    """
    def __init__(self):
        self.agent = None
        self.state = {}
        self.regional_nodes = []
        self.notification_count = 0

    @typechecked
    def _reformat_patterns_report(self, patterns_report: dict):
        unique_patterns = []
        for regional_node, local_nodes in patterns_report.items():
            for local_node, report in local_nodes.items():
                if report is not None:
                    for pattern in report:
                        if pattern["description"] not in unique_patterns:
                            unique_patterns.append(pattern)
        reformatted_report = {}
        for pattern in unique_patterns:
            reformatted_report[pattern["description"]] = {
                "occurrence": pattern["occurrence"],
                "features": pattern["features"],
                "nodes": {}
            }
            for regional_node, local_nodes in patterns_report.items():
                reformatted_report[pattern["description"]]["nodes"][regional_node] = {}
                for local_node, report in local_nodes.items():
                    if report is not None:
                        keys = ["count", "percentage"]
                        result = next(
                            (r for r in report if r["description"] == pattern["description"]),
                            None
                        )
                        result = {k: result[k] for k in keys} if result else None
                        reformatted_report[pattern["description"]]["nodes"][regional_node][local_node] = result
        return reformatted_report

    ###

    def send_notification_to_all_nodes(self, notification: dict):
        for regional_node in self.regional_nodes:
            regional_node.send_notification_to_all_nodes(notification)

    def send_notification_to_node(self, regional_name: str, local_name: str, notification: dict):
        for regional_node in self.regional_nodes:
            if regional_node.get_name() == regional_name:
                regional_node.add_notification(local_name, notification)
                break

    ### Method to get environment structure

    def get_environment_structure(self):
        structure = ""
        for regional_node in self.regional_nodes:
            structure += f"{regional_node.get_name()}:\n"
            structure += regional_node.get_environment_structure()
        return structure

    def get_environment_structure_dict(self):
        structure = {}
        for regional_node in self.regional_nodes:
            structure[regional_node.get_name()] = regional_node.get_environment_structure_dict()
        return structure

    ### Methods to manage regional nodes

    def add_regional_node(self):
        new_node = RegionalNode(len(self.regional_nodes), self)
        new_node.state["dataset_name"] = self.state.get("dataset_name", "")
        new_node.state["context"] = self.state.get("context", "")
        new_node.state["context_features"] = self.state.get("context_features", [])
        new_node.state["columns"] = {
            col["name"]: {
                "type": col["type"],
                "description": col["description"],
                "categories": col["categories"] if col["type"] in ["Categorical", "Binary"] \
                    else None
            }
            for col in self.state["columns"]
        }
        self.regional_nodes.append(
            new_node
        )

    @typechecked
    def remove_regional_node(self, node_id: int):
        self.regional_nodes = [node for node in self.regional_nodes if node.id != node_id]

    def get_regional_nodes(self):
        return self.regional_nodes

    ### Method to return a logger for a local node

    @typechecked
    def create_node_logger(self, node_id: str):
        return self.state["logger"].create_node_logger(node_id)

    ### Method to get patterns for the all the local nodes in the central node

    def get_patterns_report(self):
        patterns_report = {}
        for regional_node in self.regional_nodes:
            patterns_report[regional_node.get_name()] = regional_node.get_patterns_report()
        self.report = self._reformat_patterns_report(patterns_report)
        return self.report

    def get_undetected_patterns_from_nodes(self):
        undetected_patterns = {}
        for regional_node in self.regional_nodes:
            name, undetected_patterns_regional = regional_node.get_undetected_patterns()
            if undetected_patterns_regional is not None:
                undetected_patterns[name] = undetected_patterns_regional
        return undetected_patterns

    ### Method to update shared fields for the central node and propagate

    def update_shared(self):
        for regional_node in self.regional_nodes:
            regional_node.update_shared(
                dataset_name=self.state.get("dataset_name", ""),
                context=self.state.get("context", ""),
                context_features=self.state.get("context_features", []),
                columns=copy.deepcopy(self.state.get("columns", {}))
            )

    def receive_patterns_from_subnode(self, patterns: list, origin_node: str = ""):
        if "patterns" not in self.state:
            self.state["patterns"] = {"patterns": []}
        existing_descriptions = {p["description"] for p in self.state["patterns"]["patterns"]}
        existing_descriptions.update(
            p["description"] for p in self.state.get("llm_patterns", {}).get("patterns", [])
        )
        new_patterns = [p for p in patterns if p["description"] not in existing_descriptions]
        if new_patterns:
            last_p_id = max(
                [p.get("id", -1) for p in self.state["patterns"]["patterns"]],
                default=-1
            )
            if "notifications" not in self.state:
                self.state["notifications"] = []
            for i, pattern in enumerate(new_patterns):
                pattern["id"] = last_p_id + i + 1
                self.state["notifications"].append(
                    {
                        "type": "NEW_PATTERN",
                        "origin_node": origin_node,
                        "pattern": pattern,
                        "message": f"New pattern '{pattern['description']}' "
                                f"received from {origin_node}. "
                                "Consider reviewing and adding it to the environment if relevant.",
                        "id": self.notification_count,
                        "timestamp": str(
                            dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                        )
                    }
                )
                self.notification_count += 1

    ### Methods for data generation

    @typechecked
    def _generate_samples(self, pattern, report, num_samples: int):
        self.state["general_logger"].log.info(
            f"Generating {num_samples} samples for pattern "
            f"'{pattern['description']}' in central node using LLM."
        )
        return create_samples(
            llm_model=config["llm_agents"]["generate_samples"],
            dataset_name=self.state["dataset_name"],
            pattern=pattern,
            context={
                    "Context": self.state["context"],
                    "Features": self.state["context_features"]
                },
            report=report,
            columns=[f["name"] for f in self.state["columns"]],
            num_samples=num_samples,
            logger=self.state["general_logger"],
            temperature=1,
            verbose=False,
            max_retries=5,
            fed_mode=True
        )

    @typechecked
    def generate_samples_for_local_node(self, pattern, regional_node, num_samples: int):
        samples = []
        stats_list = []
        for reg_node in self.regional_nodes:
            if reg_node.get_name() != regional_node.get_name():
                stats = reg_node.get_sample_stats_for_pattern(pattern)
                if stats:
                    stats_list.append(stats)
        if stats_list:
            self.state["general_logger"].log.info(
                f"Calculated average statistics for pattern "
                f"'{pattern['description']}' across other nodes: {stats_list}"
            )
            avg_stats = {}
            features = [f["name"] for f in self.state["columns"]]
            numeric_features = [
                f["name"] for f in self.state["columns"]
                if f["type"] in ["Continuous Integer", "Continuous Real"]
            ]
            for feature in features:
                feature_stats = [s[feature] for s in stats_list]
                if feature in numeric_features:
                    avg_stats[feature] = {
                        "min":    sum(s["min"]    for s in feature_stats) / len(feature_stats),
                        "max":    sum(s["max"]    for s in feature_stats) / len(feature_stats),
                        "mean":   sum(s["mean"]   for s in feature_stats) / len(feature_stats),
                        "median": sum(s["median"] for s in feature_stats) / len(feature_stats),
                        "std":    sum(s["std"]    for s in feature_stats) / len(feature_stats),
                        "q25":    sum(s["q25"]    for s in feature_stats) / len(feature_stats),
                        "q75":    sum(s["q75"]    for s in feature_stats) / len(feature_stats),
                        "skew":   sum(s["skew"]   for s in feature_stats) / len(feature_stats),
                        "null_count": sum(s["null_count"] for s in feature_stats),
                    }
                else:
                    merged_pct = {}
                    merged_totals = {}
                    for s in feature_stats:
                        for cat, pct in s["value_counts_pct"].items():
                            cat = to_native(cat)
                            pct = to_native(pct)
                            merged_pct[cat] = merged_pct.get(cat, 0) + pct
                            merged_totals[cat] = merged_totals.get(cat, 0) + 1

                    avg_value_counts_pct = {
                        cat: round(total_pct / merged_totals[cat], 1)
                        for cat, total_pct in merged_pct.items()
                    }

                    avg_stats[feature] = {
                        "categories": list(
                            set(cat for s in feature_stats for cat in s["categories"])
                        ),
                        "value_counts_pct": avg_value_counts_pct,
                        "null_count": sum(s["null_count"] for s in feature_stats),
                    }
            merged_corr = {}
            merged_corr_counts = {}
            for s in stats_list:
                for alert in s.get("correlation_alerts", []):
                    key = (alert["feature_1"], alert["feature_2"])
                    merged_corr[key] = merged_corr.get(key, 0) + alert["correlation"]
                    merged_corr_counts[key] = merged_corr_counts.get(key, 0) + 1

            avg_correlation_alerts = [
                {
                    "feature_1": f1,
                    "feature_2": f2,
                    "correlation": round(total / merged_corr_counts[(f1, f2)], 3),
                    "sample_count": merged_corr_counts[(f1, f2)],
                }
                for (f1, f2), total in merged_corr.items()
            ]
            avg_correlation_alerts.sort(key=lambda a: abs(a["correlation"]), reverse=True)

            avg_stats["correlation_alerts"] = avg_correlation_alerts
        report = ("Not enough samples found to calculate statistics for pattern. "
                  "You MUST use your domain knowledge and internal statistical "
                  "patterns to synthesize data that is logical and realistic for "
                  "the given pattern") \
                 if not stats_list else json.dumps(avg_stats, cls=NpEncoder)

        samples = self._generate_samples(
            pattern,
            report,
            num_samples
        )

        return samples

    ### Method to get stats report for a node

    def get_stats_for_nodes(self):
        stats_report = {}
        for regional_node in self.regional_nodes:
            stats_report[regional_node.get_name()] = regional_node.get_stats_for_nodes()
        return stats_report

    def get_stats_for_node(self, regional_name: str, local_name: str):
        for regional_node in self.regional_nodes:
            if regional_node.get_name() == regional_name:
                return regional_node.get_stats_for_node(local_name)

    ### Methods to export / import

    def to_dict(self):
        dictionary = {
            "state": copy.deepcopy(self.state),
            "regional_nodes": [node.to_dict() for node in self.regional_nodes]
        }
        dictionary["state"].pop("general_logger", None)
        dictionary["state"].pop("logger", None)
        return dictionary

    @typechecked
    def from_dict(self, data: dict):
        general_logger = self.state.get("general_logger")
        logger = self.state.get("logger")

        self.state = data["state"]
        self.state["general_logger"] = general_logger
        self.state["logger"] = logger
        if "llm_patterns" in data["state"]:
            self.state["llm_patterns"] = data["state"]["llm_patterns"]
        if "patterns" in data["state"]:
            self.state["patterns"] = data["state"]["patterns"]
        self.regional_nodes = []
        for node_data in data.get("regional_nodes", []):
            node = RegionalNode(node_data["id"], self)
            node.from_dict(node_data)
            self.regional_nodes.append(node)
