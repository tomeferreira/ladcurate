"""
Module for checking the context of a dataset using patterns extracted from LLM responses.
"""

import json
import pandas as pd
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from typeguard import typechecked

from .prompt_context import get_context_patterns
from .search_patterns import search_patterns_in_dataset
from .compare_patterns import compare_patterns
from ..loggers.loggers import RunLogger

@typechecked
def _build_similarity_graph(
        n_patterns: int,
        similarity_matrix: np.array,
        similarity_threshold: float
    ) -> nx.Graph:

    graph = nx.Graph()

    # Add nodes
    for i in range(n_patterns):
        # Assuming each response has 5 patterns, adjust as necessary
        graph.add_node(i, llm_id=i//5, pattern_id=i%5)

    # Add edges based on threshold
    mask = np.triu(similarity_matrix >= similarity_threshold, k=1)

    edges = np.argwhere(mask)

    for i, j in edges:
        graph.add_edge(int(i), int(j), weight=float(similarity_matrix[i, j]))

    return graph

@typechecked
def _count_features(pattern):
    return len(pattern.get("features", {}))

@typechecked
def _get_top_5_patterns_using_graph(
    similarity_matrix: np.array,
    pattern_dict_list: list,
    similarity_threshold: float = 0.6,
    draw_graph: bool = False
) -> list:
    counts = [len(resp["patterns"]) for resp in pattern_dict_list]
    total_patterns = sum(counts)

    graph = _build_similarity_graph(total_patterns,
                                    similarity_matrix,
                                    similarity_threshold=similarity_threshold)

    components = list(nx.connected_components(graph))

    top_5_groups = sorted(components, key=len, reverse=True)[:5]

    selected_nodes = []

    for group in top_5_groups:
        best_node = None
        best_degree = -1
        best_feature_count = float("inf")

        for node in group:
            degree = graph.degree(node)

            pattern = pattern_dict_list[node // 5]["patterns"][node % 5]
            feature_count = _count_features(pattern)

            if degree > best_degree \
                or (degree == best_degree and feature_count < best_feature_count):
                best_node = node
                best_degree = degree
                best_feature_count = feature_count

        selected_nodes.append(best_node)

    print(f"Selected nodes: {selected_nodes}")

    pattern_list = [
        pattern_dict_list[node // 5]["patterns"][node % 5]
        for node in selected_nodes
    ]

    if draw_graph:
        nx.draw(graph, with_labels=True)
        plt.show()

    return pattern_list

@typechecked
def _get_top_5_patterns_using_clustering(
    similarity_matrix: np.array,
    pattern_dict_list: list,
    n_clusters: int = 5,
    verbose: bool = False
) -> list:
    distance_matrix = 1 - similarity_matrix

    agglomerative = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average"
    )

    labels = agglomerative.fit_predict(distance_matrix)

    pattern_list = []
    for cluster in range(n_clusters):
        cluster_indices = np.where(labels == cluster)[0]

        if verbose:
            print(cluster_indices)

        best_node = None
        best_feature_count = float("inf")

        for node in cluster_indices:

            pattern = pattern_dict_list[node // 5]["patterns"][node % 5]
            feature_count = _count_features(pattern)

            if feature_count < best_feature_count:
                best_node = node
                best_feature_count = feature_count
        pattern_list.append(pattern_dict_list[best_node // 5]["patterns"][best_node % 5])
    return pattern_list

@typechecked
def check_context_multiple_llms(
        df: pd.DataFrame,
        temperature = 0.1,
        system_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\system_prompt.txt",
        user_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\user_prompt_report.txt",
        prompt_dataset_info_path = "src\\curatedata\\resources\\prompts\\dataset_info\\bccoimbra.json",
        llm_models_path = "src\\curatedata\\resources\\prompts\\llm_list.json",
        logs_path = "src\\curatedata\\logs",
        with_report = False,
        verbose = False
    ):

    with open(llm_models_path, "r", encoding="utf-8") as f:
        models = json.load(f)["models"]

    pattern_dict_list = []
    for model in models:
        logger = RunLogger(run_id=f"context_checking_{model}", base_log_dir=logs_path)
        patterns = get_context_patterns(df,
                                        model,
                                        logger,
                                        temperature,
                                        system_prompt_template_path,
                                        user_prompt_template_path,
                                        prompt_dataset_info_path,
                                        logs_path,
                                        with_report,
                                        verbose)
        pattern_dict_list.append(patterns)

    if len(pattern_dict_list) == 0:
        raise ValueError("No patterns found.")

    n_responses = len(pattern_dict_list)
    if n_responses == 1:
        search_results = search_patterns_in_dataset(pattern_dict_list[0]["patterns"], df)
    else:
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
        if verbose:
            print(f"Similarity matrix: {similarity_matrix}")

        # pattern_list = _get_top_5_patterns_using_graph(similarity_matrix, pattern_dict_list, draw_graph=False)
        pattern_list = _get_top_5_patterns_using_clustering(similarity_matrix,
                                                            pattern_dict_list,
                                                            n_clusters=5,
                                                            verbose=verbose)

        search_results = search_patterns_in_dataset(pattern_list, df)
        print("Search results:")
        for pattern, result in search_results.items():
            print(f"Pattern: {pattern}")
            print(f"Count: {result["count"]}")
            print(f"Percentage: {result["percentage"]:.2f}%")
            print(f"Accuracy: {result["accuracy"]}%")
            print(f"Occurrence: {result["occurrence"]}")

    return search_results

@typechecked
def check_context_single_llm(
        df: pd.DataFrame,
        logger: RunLogger,
        temperature: float = 0.1,
        llm_model: str = "openai/gpt-oss-120b:free",
        system_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\system_prompt.txt",
        user_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\user_prompt_report.txt",
        prompt_dataset_info_path = "src\\curatedata\\resources\\prompts\\dataset_info\\bccoimbra.json",
        logs_path = "src\\curatedata\\logs",
        with_report = False,
        verbose = False
    ):
    pattern_dict = get_context_patterns(df,
                                        llm_model,
                                        logger,
                                        temperature,
                                        system_prompt_template_path,
                                        user_prompt_template_path,
                                        prompt_dataset_info_path,
                                        logs_path,
                                        with_report,
                                        verbose)

    if pattern_dict is None:
        raise ValueError("No patterns found.")

    search_results = search_patterns_in_dataset(pattern_dict["patterns"], df)

    print("Search results:")
    for pattern, result in search_results.items():
        print(f"Pattern: {pattern}")
        print(f"Count: {result["count"]}")
        print(f"Percentage: {result["percentage"]:.2f}%")
        print(f"Accuracy: {result["accuracy"]}%")
        print(f"Occurrence: {result["occurrence"]}")

    return search_results


if __name__ == "__main__":
    dataset = pd.read_csv("datasets/yeast.csv")
    logger = RunLogger(run_id="test_context_checking", base_log_dir="src\\curatedata\\logs")
    check_context_single_llm(dataset,
                             logger,
                             with_report=True,
                             prompt_dataset_info_path="src\\curatedata\\resources\\prompts\\dataset_info\\yeast.json")
