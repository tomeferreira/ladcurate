"""
Module to define the data structures used in the dataset documentation process.
"""

from dataclasses import dataclass

@dataclass()
class DatacardInfo:
    """
    Structure to hold the strings that will be used in the data card for dataset documentation.
    """
    ## Summary Information
    dataset_name: str
    summary: str
    dataset_link: str
    data_card_authors: str
    ## Authorship

    ## Dataset Overview
    data_subjects: str
    dataset_snapshot: str
    content_description: str
    complexity_overview: str
    descriptive_statistics: str
    #...
    ##
