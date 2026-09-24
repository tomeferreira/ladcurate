"""
Module with the CentralNode class, which represents the central node in a federated simulation.
"""
import copy
import datetime as dt
import json
import numpy as np
import pandas as pd
from typeguard import typechecked

from src.curatedata.app.core.regional_node.regional_node import RegionalNode
from src.curatedata.utils.helpers import load_config
from src.curatedata.llm.create_samples import create_samples

config = load_config()

class NpEncoder(json.JSONEncoder):
    """
    Custom JSON encoder to handle NumPy data types and pandas NA values for serialization.
    """
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if o is pd.NA or (isinstance(o, float) and pd.isna(o)):
            return None
        return super().default(o)

def to_native(x):
    """
    Funtion to convert numpy data types to native Python types for serialization.
    """
    if isinstance(x, np.generic):
        return x.item()
    return x

class CentralNode:
    """
    Represents the central node in the federated simulation.
    It can have multiple regional nodes associated with it.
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
                        (
                            reformatted_report[pattern["description"]]
                            ["nodes"][regional_node][local_node]
                        ) = result
        return reformatted_report

    ###

    def send_notification_to_all_nodes(self, notification: dict):
        """
        Notifies all regional_nodes, which in turn notify all their local nodes.

        Args:
            notification (dict): The notification dictionary containing \
                                 information to be sent to all nodes.
        """
        for regional_node in self.regional_nodes:
            regional_node.send_notification_to_all_nodes(notification)

    def send_notification_to_node(self, regional_name: str, local_name: str, notification: dict):
        """
        Notifies a specific local_node, by notifying the regional_node,
        which in turn will notify the local node.

        Args:
            regional_name (str): The name of the regional node to notify.
            local_name (str): The name of the local node to notify.
            notification (dict): The notification dictionary containing \
                                    information to be sent to the local node.
        """
        for regional_node in self.regional_nodes:
            if regional_node.get_name() == regional_name:
                regional_node.add_notification(local_name, notification)
                break

    ### Method to get environment structure

    def get_environment_structure(self):
        """
        Returns a string representation of the environment structure
        for all regional nodes and their local nodes.

        Returns:
            str: A string representation of the environment structure.
        """
        structure = ""
        for regional_node in self.regional_nodes:
            structure += f"{regional_node.get_name()}:\n"
            structure += regional_node.get_environment_structure()
        return structure

    def get_environment_structure_dict(self):
        """
        Returns a dictionary representation of the environment structure
        for all regional nodes and their local nodes.

        Returns:
            dict: A dictionary where keys are regional node names and values are \
                  dictionaries representing the structure of their local nodes.
        """
        structure = {}
        for regional_node in self.regional_nodes:
            structure[regional_node.get_name()] = regional_node.get_environment_structure_dict()
        return structure

    ### Methods to manage regional nodes

    def add_regional_node(self):
        """
        Creates a new RegionalNode instance, initializing it.
        """
        new_node = RegionalNode(len(self.regional_nodes), self)
        new_node.update_shared(
            self.state.get("dataset_name", ""),
            self.state.get("context", ""),
            self.state.get("context_features", ""),
            {
                col["name"]: {
                    "type": col["type"],
                    "description": col["description"],
                    "categories": col["categories"] if col["type"] in ["Categorical", "Binary"] \
                        else None
                }
                for col in self.state["columns"]
            }
        )
        self.regional_nodes.append(
            new_node
        )

    @typechecked
    def remove_regional_node(self, node_id: int):
        """
        Removes a regional node based on its ID.

        Args:
            node_id (int): The ID of the regional node to be removed.
        """
        self.regional_nodes = [node for node in self.regional_nodes if node.id != node_id]

    def get_regional_nodes(self):
        """
        Returns the list of regional nodes associated with the central node.

        Returns:
            list: A list of RegionalNode instances associated with the central node.
        """
        return self.regional_nodes

    ### Method to return a logger for a local node

    @typechecked
    def create_node_logger(self, node_id: str):
        """
        Creates and returns a logger for a specific local node based on its ID.

        Args:
            node_id (str): The ID of the local node for which to create a logger.
        Returns:
            Logger: A logger instance for the specified local node.
        """
        return self.state["logger"].create_node_logger(node_id)

    ### Method to get patterns for the all the local nodes in the central node

    def get_patterns_report(self):
        """
        Returns a report of patterns for all local nodes in the central node,
        reformatted for easier analysis.

        Returns:
            dict: A dictionary containing the reformatted patterns report for all local nodes.
        """
        patterns_report = {}
        for regional_node in self.regional_nodes:
            patterns_report[regional_node.get_name()] = regional_node.get_patterns_report()
        self.report = self._reformat_patterns_report(patterns_report)
        return self.report

    def get_undetected_patterns_from_nodes(self):
        """
        Returns a dictionary of undetected patterns (clusters) from all local nodes,
        by querying the regional nodes.
        """
        undetected_patterns = {}
        for regional_node in self.regional_nodes:
            name, undetected_patterns_regional = regional_node.get_undetected_patterns()
            if undetected_patterns_regional is not None:
                undetected_patterns[name] = undetected_patterns_regional
        return undetected_patterns

    ### Method to update shared fields for the central node and propagate

    def update_shared(self):
        """
        Propagates shared fields (dataset name, context, context features, and columns)
        to all regional nodes, ensuring consistency across the federated environment.
        """
        for regional_node in self.regional_nodes:
            regional_node.update_shared(
                dataset_name=self.state.get("dataset_name", ""),
                context=self.state.get("context", ""),
                context_features=self.state.get("context_features", []),
                columns=copy.deepcopy(self.state.get("columns", {}))
            )

    def receive_patterns_from_subnode(self, patterns: list, origin_node: str = ""):
        """
        Receives a patttern notification from a local node and adds it to the central node's state.

        Args:
            patterns (list): A list of pattern dictionaries received from a local node.
            origin_node (str): The name of the node from which the patterns originated.
        """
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
        """
        Generates samples for a specific pattern by aggregating statistics from other
        regional nodes, and then using an LLM to create synthetic samples based on the
        aggregated statistics.

        Args:
            pattern (dict): The pattern for which to generate samples.
            regional_node (RegionalNode): The regional node requesting the sample generation.
            num_samples (int): The number of samples to generate.
        Returns:
            list: A list of generated samples based on the provided pattern and aggregated statistics.
        """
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
        """
        Returns a dictionary containing statistics for all local nodes, 
        aggregated by their respective regional nodes.

        Returns:
            dict: A dictionary where keys are regional node names and values are
        """
        stats_report = {}
        for regional_node in self.regional_nodes:
            stats_report[regional_node.get_name()] = regional_node.get_stats_for_nodes()
        return stats_report

    def get_stats_for_node(self, regional_name: str, local_name: str):
        """
        Returns a string containing statistics for a specific local node.

        Returns:
            str: A string representation of the statistics for the specified local node.
        """
        for regional_node in self.regional_nodes:
            if regional_node.get_name() == regional_name:
                return regional_node.get_stats_for_node(local_name)

    ### Methods to export / import

    def to_dict(self):
        """
        Function to export the environment.

        Returns:
            dict: A dictionary representation of the environment.
        """
        dictionary = {
            "state": copy.deepcopy(self.state),
            "regional_nodes": [node.to_dict() for node in self.regional_nodes]
        }
        dictionary["state"].pop("general_logger", None)
        dictionary["state"].pop("logger", None)
        return dictionary

    @typechecked
    def from_dict(self, data: dict):
        """
        Function to import the environment from a dictionary representation.

        Args:
            data (dict): A dictionary representation of the environment.
        """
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
