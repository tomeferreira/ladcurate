import copy
import pandas as pd
from typeguard import typechecked

from src.curatedata.llm.search_patterns import search_patterns_in_dataset
from src.curatedata.llm.helpers import search_pattern_helper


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
