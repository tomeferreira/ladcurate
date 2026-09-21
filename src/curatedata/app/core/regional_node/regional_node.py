import io
import copy
import pandas as pd
from typeguard import typechecked

from src.curatedata.app.core.local_node.local_node import LocalNode
from src.curatedata.utils.helpers import get_correlation_alerts
from src.curatedata.documentation.data_card import DataCard
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary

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
                            "skew": float(samples[feature].skew()) if not \
                                pd.isna(samples[feature].skew()) else None,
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
                            "categories": [x.item() if hasattr(x, 'item') \
                                           else x for x in col.unique().tolist()],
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
                            else "numeric" if col["type"] in [
                                "Continuous Integer", "Continuous Real"
                            ]
                            else "unsupported"
                        for key, col in node.state["columns"].items()
                    }
                )
                node.state["report"] = report.get_description()
                sensitive_report, node.state["sensitive_report_str"] = get_ydataprofiling_report_summary(
                    node.state["dataset"],
                    schema = {
                        key: "categorical" if col["type"] in ["Categorical", "Binary"]
                            else "numeric" if col["type"] in [
                                "Continuous Integer", "Continuous Real"
                            ]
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
