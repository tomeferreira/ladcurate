"""
Module for the LocalNode class, which represents a local node in the federated simulation.
"""
import copy
import pandas as pd
from typeguard import typechecked

from src.curatedata.llm.search_patterns import search_patterns_in_dataset
from src.curatedata.llm.helpers import search_pattern_helper
from src.curatedata.app.helpers import init_card_json


class LocalNode:
    """
    Represents a local node in the federated simulation.
    """

    @typechecked
    def __init__(self, node_id: int, parent):
        self.name = f"Local Node {node_id + 1}"
        self.id = node_id
        self.state = {}
        self.state["patterns"] = {}
        self.state["patterns"]["patterns"] = []
        init_card_json(self.state)
        self.parent = parent

    ### Methods to check on node

    def is_setup(self):
        """
        Checks if the local node is set up.
        
        Returns:
            bool: True if the local node is set up, False otherwise.
        """
        return self.state.get("is_setup", False)

    ### Methods to get values from object

    def get_name(self):
        """Returns the name of the local node."""
        return self.name

    def get_id(self):
        """Returns the ID of the local node."""
        return self.id

    ### Methods to update values in object

    @typechecked
    def set_name(self, name: str):
        """
        Sets the name of the local node.

        Args:
            name (str): The new name for the local node.
        """
        self.name = name

    @typechecked
    def set_logger(self, logger):
        """
        Sets the logger for the local node.

        Args:
            logger: The logger instance to be set for the local node.
        """
        self.state["logger"] = logger

    ### Methods to add notifications

    def add_notification(self, notification: dict):
        """
        Adds a notification to the local node's state.
        """
        if "notifications" not in self.state:
            self.state["notifications"] = []
        self.state["notifications"].append(notification)

    ### Methods to get patterns for the local node

    def get_patterns_report(self):
        """
        Retrieves a report of patterns detected in the local node's dataset.

        Returns:
            dict: A report containing the detected patterns and their occurrences in the dataset.
        """
        if "patterns" in self.state and self.state["patterns"].get("patterns") \
          and self.state.get("dataset") is not None:
            self.state["context_report"] = search_patterns_in_dataset(
                patterns=self.state["patterns"]["patterns"],
                dataset=copy.deepcopy(self.state["dataset"])
            )
        return self.state.get("context_report", None)

    def get_undetected_patterns(self):
        """
        Retrieves the undetected patterns (clusters) for the local node.

        Returns:
            tuple: A tuple containing the name of the local node \
                and the undetected patterns.
        """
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
        """
        Updates shared fields for the local node, including
        dataset name, context, context features, and columns.
        """
        self.state["dataset_name"] = dataset_name
        self.state["card_json"]["summary"]["dataset_name"] = dataset_name
        self.state["context"] = context
        self.state["card_json"]["summary"]["dataset_description"] = context
        self.state["context_features"] = context_features
        self.state["columns"] = columns

    def send_patterns_to_central_node(self):
        """
        Sends the detected patterns from the local node to the central node,
        to notify any new patterns.
        """
        if "patterns" in self.state:
            self.parent.send_patterns_from_subnode_to_central(
                self.state["patterns"]["patterns"], self.name
            )

    ### Methods for data generation

    @typechecked
    def get_samples_from_neighbouring_nodes(self, pattern: dict, num_samples: int):
        """
        Retrieves samples from neighbouring local nodes for a given pattern, excluding itself.
        For this end, it calls the regional node to get samples from other local nodes.

        Returns:
            pd.DataFrame: A DataFrame containing the retrieved samples.
        """
        return self.parent.get_samples_from_neighbouring_nodes(
            pattern,
            num_samples,
            self
        )

    @typechecked
    def generate_samples(self, pattern: dict, num_samples: int):
        """
        Calls the regional node to generate synthetic samples for a given pattern
        using the central node's capabilities.

        Returns:
            pd.DataFrame: A DataFrame containing the generated synthetic samples.
        """
        return self.parent.generate_samples_for_local_node(
            pattern,
            num_samples
        )

    @typechecked
    def get_samples(self, pattern: dict):
        """
        Returns the samples from the local node's dataset that match a given pattern.

        Returns:
            pd.DataFrame: A DataFrame containing the samples that match the pattern.
        """
        mask = search_pattern_helper(pattern, self.state["dataset"])

        df_occurrence = self.state["dataset"][mask]

        return df_occurrence

    ### Information gathering methods

    def get_stats(self):
        """
        Retrieves statistics for the local node, including variables and correlations.

        Returns:
            dict: A dictionary containing the variables and correlations statistics.
        """
        return {
            "variables": self.state.get("sensitive_report", None).variables,
            "correlations": self.state.get("sensitive_report", None).correlations
        }

    def get_sensitive_report(self):
        """
        Retrieves the sensitive report for the local node.

        Returns:
            dict: A dictionary containing the sensitive report.
        """
        return self.state.get("sensitive_report_str", None)

    ### Methods to export / import

    def to_dict(self):
        """
        Exports the local node to a dictionary representation, excluding certain fields.

        Returns:
            dict: A dictionary representation of the local node.
        """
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
        """
        Imports the local node from a dictionary representation, reconstructing its state.
        """
        self.name = data["name"]
        self.id = data["id"]
        self.state = data["state"]
        self.state["dataset"] = pd.DataFrame(
            self.state["dataset"]
        ) if self.state["dataset"] is not None else None
