import streamlit as st

from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.llm.prompt_context import get_context_patterns
from src.curatedata.utils.helpers import load_config
from src.curatedata.loggers.loggers import RunLogger, FederatedSession
from src.curatedata.app.helpers import init_card_json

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

    ### ---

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

    ### Methods to manage regional nodes

    def add_regional_node(self):
        self.regional_nodes.append(
            RegionalNode(node_id = len(self.regional_nodes))
        )

    def remove_regional_node(self, node_id: int):
        self.regional_nodes = [node for node in self.regional_nodes if node.id != node_id]

    def get_regional_nodes(self):
        return self.regional_nodes
