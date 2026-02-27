"""
Module for checking the context of a dataset using patterns extracted from LLM responses.
"""

import pandas as pd
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

from .prompt_context import get_context_patterns
from .search_patterns import search_patterns_in_dataset
from .compare_patterns import compare_patterns

def _build_similarity_graph(
        n_patterns: int,
        similarity_matrix: np.array,
        similarity_threshold: float
    ) -> nx.Graph:

    G = nx.Graph()

    # Add nodes
    for i in range(n_patterns):
        # Assuming each response has 5 patterns, adjust as necessary
        G.add_node(i, llm_id=i//5, pattern_id=i%5)

    # Add edges based on threshold
    mask = np.triu(similarity_matrix >= similarity_threshold, k=1)

    edges = np.argwhere(mask)

    for i, j in edges:
        G.add_edge(int(i), int(j), weight=float(similarity_matrix[i, j]))

    return G


def check_context(df: pd.DataFrame):
    ### NOT COMPLETE ###
    pattern_dict_list = get_context_patterns()

    if len(pattern_dict_list) == 0:
        raise ValueError("No patterns found.")

    n_responses = len(pattern_dict_list)
    if n_responses == 1:
        search_results = search_patterns_in_dataset(pattern_dict_list[0]["patterns"], df)
    else:
        similarity_threshold = 0.6
        pattern_lists = [resp["patterns"] for resp in pattern_dict_list]
        counts = [len(pl) for pl in pattern_lists]
        offsets = np.cumsum([0] + counts[:-1])
        total_patterns = sum(counts)
        similarity_matrix = np.zeros((total_patterns, total_patterns))

        for i in range(len(pattern_lists)):
            for j in range(i, len(pattern_lists)):
                for k in range(counts[i]):
                    for l in range(counts[j]):
                        idx_i = int(offsets[i] + k)
                        idx_j = int(offsets[j] + l)
                        if idx_i == idx_j:
                            similarity_matrix[idx_i, idx_j] = 1.0
                        else:
                            sim = compare_patterns(pattern_lists[i][k], pattern_lists[j][l])
                            similarity_matrix[idx_i, idx_j] = sim
                            similarity_matrix[idx_j, idx_i] = sim
        print(f"Similarity matrix: {similarity_matrix}")
        G = _build_similarity_graph(total_patterns, similarity_matrix, similarity_threshold)
        print(f"Graph edges: {G.edges(data=True)}")
        cliques = list(nx.find_cliques(G))
        print(f"Cliques: {cliques}")
        components = list(nx.connected_components(G))
        print(f"Connected components: {components}")

        top_5_groups = sorted(components, key=len, reverse=True)[:5]

        # TEMP to get 5 patterns #
        first_elements = [list(group)[0] for group in top_5_groups]

        pattern_list = [
            pattern_dict_list[node // 5]["patterns"][node % 5] 
            for node in first_elements
        ]

        nx.draw(G, with_labels=True)

        plt.show()

        ###### TEMP ######
        search_results = search_patterns_in_dataset(pattern_list, df)
        print(f'Search results: {search_results}')
        ##################

    # return search_results
    return


if __name__ == "__main__":
    dataset = pd.read_csv("datasets/bccoimbra.csv")
    print(check_context(dataset))
