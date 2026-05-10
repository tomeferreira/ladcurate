import streamlit as st

from src.curatedata.llm.prompt_context import get_context_patterns
from src.curatedata.llm.search_patterns import search_patterns_in_dataset
from src.curatedata.utils.helpers import load_config

config = load_config()

def get_patterns(
        dataset_name: str,
        context: dict,
        ):
    return get_context_patterns(
        llm_model=config["llm_agents"]["pattern"],
        dataset_name=dataset_name,
        context=context,
        path="patterns.json",
        logger=st.session_state.central_node.state["general_logger"]
    )

class LocalNode:
    """
    Represents a local node in the federated simulation.
    The state is used as session_state for the streamlit frontend.
    """
    def __init__(self, node_id: int):
        self.name = f"Local Node {node_id + 1}"
        self.id = node_id
        self.state = {}

    ### Methods to update values in object

    def set_name(self, name: str):
        self.name = name

    ### Methods to get patterns for the local node

    def get_patterns_report(self):
        if "context_report" not in self.state:
            self.state["context_report"] = search_patterns_in_dataset(
                patterns=self.state["llm_patterns"]["patterns"],
                dataset=self.state["dataset"].copy()
            )
        return self.state.get("context_report", None)

class RegionalNode:
    """
    Represents a regional node in the federated simulation.
    It can have multiple local nodes associated with it.
    The state is used as session_state for the streamlit frontend.
    """
    def __init__(self, node_id: int):
        self.name = f"Regional Node {node_id + 1}"
        self.id = node_id
        self.state = {}
        self.local_nodes = []

    ### Methods to update values in object

    def set_name(self, name: str):
        self.name = name

    ### Methods to manage local nodes

    def add_local_node(self):
        self.local_nodes.append(
            LocalNode(node_id = len(self.local_nodes))
        )

    def remove_local_node(self, node_id: int):
        self.local_nodes = [node for node in self.local_nodes if node.id != node_id]

    def get_local_nodes(self):
        return self.local_nodes

    ### Methods to get patterns for the local nodes in the regional node

    def get_patterns_report(self):
        patterns = {}
        for local_node in self.local_nodes:
            patterns[local_node.name] = local_node.get_patterns_report()
        return patterns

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

    def _reformat_patterns_report(self, patterns_report):
        reformatted_report = {}
        for pattern in self.state["llm_patterns"]["patterns"]:
            reformatted_report[pattern["description"]] = {
                "occurrence": pattern["occurrence"],
                "features": pattern["features"],
                "nodes": {}
            }
            for regional_node, local_nodes in patterns_report.items():
                reformatted_report[pattern["description"]]["nodes"][regional_node] = {}
                for local_node, report in local_nodes.items():
                    keys = ["count", "percentage"]
                    result = next(
                        (r for r in report if r["description"] == pattern["description"]),
                        None
                    )
                    result = {k: result[k] for k in keys} if result else None
                    reformatted_report[pattern["description"]]["nodes"][regional_node][local_node] = result
        return reformatted_report

    ### Methods to manage regional nodes

    def add_regional_node(self):
        self.regional_nodes.append(
            RegionalNode(node_id = len(self.regional_nodes))
        )

    def remove_regional_node(self, node_id: int):
        self.regional_nodes = [node for node in self.regional_nodes if node.id != node_id]

    def get_regional_nodes(self):
        return self.regional_nodes

    ### ---

    def get_patterns_report(self):
        patterns_report = {}
        for regional_node in self.regional_nodes:
            patterns_report[regional_node.name] = regional_node.get_patterns_report()
        report = self._reformat_patterns_report(patterns_report)
        return report
