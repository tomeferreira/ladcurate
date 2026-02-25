"""
Module to define the DataCard class for dataset documentation.
"""

import json
import os
import shutil
import pandas as pd
from jinja2 import Template
from pathlib import Path

from src.curatedata.profiling.statistics import fetch_statistics
from .models import DatacardInfo

class DataCard():
    """
    Class to create and manage a data card for dataset documentation.
    """

    def __init__(
        self,
        dataset_name: str,
        card_path: str = None,
        save_path: str = "output"
    ):
        self.dataset_name = dataset_name
        self.save_path = save_path
        self.stats = None

        self.info = DatacardInfo(
            general_statistics = "",
            complexity_statistics = "",
            feature_statistics = "",
            missing_count_per_feature = "",
            imputation_methods = "",
            method_comparison = "",
            context = ""
        )

        os.makedirs(save_path, exist_ok=True)

        if card_path is None:
            self.card_path = self._create_card(save_path)
        else:
            self.card_path = card_path

    def _create_card(
        self,
        save_path: str
    ):
        card_path = os.path.join(save_path,"data_card_" + self.dataset_name + ".md")
        copy_path = os.path.join("src","curatedata","resources","data_card_template_test.md")
        shutil.copyfile(copy_path, card_path)

        return card_path

    def _format_general_overview(
        self,
        target: str
    ) -> str:

        general_statistics = str()
        general_statistics += f"Nº rows | {self.stats.n_rows}\n"
        general_statistics += f"Nº features | {self.stats.n_features}\n"
        if target is not None:
            general_statistics += f"Nº classes | {self.stats.n_classes}\n"
        general_statistics += f"""Nº missing instances | {self.stats.missing_values_count}\n \
                                % of missing instances | {round(self.stats.missing_values_percentage,2)}\n"""
        general_statistics += f"""Nº duplicate rows | {self.stats.duplicate_rows_count}\n \ 
                                % of duplicate rows | {round(self.stats.duplicate_rows_percentage,2)}\n"""

        return general_statistics

    def _format_complexity_overview(
        self,
        target: str
    ) -> str:
        complexity_overview = str()
        if target is not None:
            for metric, value in self.stats.complexity_metrics.items():
                complexity_overview += f"{metric} | {round(value,2)}\n"

        return complexity_overview

    def _format_feature_statistics(
        self
    ) -> str:

        list_of_statistics = ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "mode"]

        feature_statistics = "Statistic"
        aux_str = "\n ---"
        for feature in self.stats.feature_types.keys():
            feature_statistics += f" | {feature}"
            aux_str += " | ---"
        feature_statistics += aux_str + "\n"
        for stat in list_of_statistics:
            aux_str = stat
            if stat == "count":
                for feature in self.stats.feature_types.keys():
                    feature_count = self.stats.n_rows - self.stats.missing_values_count_per_feature[feature]
                    aux_str += " | " + str(feature_count)
            elif stat == "mode":
                for feature in self.stats.feature_types.keys():
                    if (self.stats.categorical_summary is not None) and \
                       (feature in self.stats.categorical_summary.keys()):
                        aux_str += " | " + str(self.stats.categorical_summary[feature]["Mode"])
                    else:
                        aux_str += " | " + "N/A"
            else:
                for feature in self.stats.feature_types.keys():
                    if (self.stats.numeric_summary is not None) and \
                       (feature in self.stats.numeric_summary.keys()):
                        aux_str += " | " + str(round(self.stats.numeric_summary[feature][stat],2))
                    else:
                        aux_str += " | " + "N/A"
            feature_statistics += aux_str + "\n"


        return feature_statistics

    def _format_missing_data_per_feature(
        self
    ) -> str:
        missing_data_per_feature = ""
        for feature in self.stats.feature_types.keys():
            missing_data_per_feature += f"""{feature} | \
                                        {self.stats.missing_values_count_per_feature[feature]} | \
                                        {round(self.stats.missing_values_percentage_per_feature[feature],2)}\n"""

        return missing_data_per_feature

    def _format_imputers(
        self,
        imputers: list
    ) -> str:
        imputation_methods = ""
        for imputer in imputers:
            imputation_methods += f"- {imputer}: more info\n"

        return imputation_methods

    def _format_missing_data_comparison(
        self,
        pareto_path: str,
        performance_path: str
    ) -> None:
        comparison = f"""![Pareto Curve]({pareto_path})\n \
                         ![Performance Comparison]({performance_path})\n"""
        return comparison

    def _format_context_checking(
        self,
        context_checking_results: dict
    ) -> str:
        context_str = ""
        for pattern_desc, pattern_info in context_checking_results.items():
            context_str += f"### {pattern_desc}\n"
            context_str += f"- Count: {pattern_info["count"]}\n"
            context_str += f"- Percentage: {round(pattern_info["percentage"],2)}%\n"
            context_str += f"- Count (not label): {pattern_info["count_not_label"]}\n"
            context_str += f"- Accuracy: {round(pattern_info["accuracy"],2)}%\n"
            context_str += f"- Features: {", ".join(pattern_info["features"])}\n"
            context_str += "- Matching Rows (up to 5):\n"

            for row in pattern_info["matching_rows"]:
                row_str = "  - " + ", ".join([f"{col}: {val}" for col, val in row.items()])
                context_str += row_str + "\n"

        return context_str

    def update_overview(
        self,
        dataset: pd.DataFrame,
        target: str
    ) -> None:

        self.stats = fetch_statistics(dataset, target)

        self.info.general_statistics=self._format_general_overview(target),
        self.info.complexity_statistics=self._format_complexity_overview(target),
        self.info.feature_statistics=self._format_feature_statistics()

        return

    def update_missing_data(
        self,
        results_path: str,
        pareto_path: str,
        performance_path: str
    ) -> None:
        results = json.load(open(results_path, encoding="utf-8"))

        self.info.missing_count_per_feature = self._format_missing_data_per_feature()
        self.info.imputation_methods = self._format_imputers(results["imputers"])
        self.info.method_comparison = self._format_missing_data_comparison(pareto_path, performance_path)

        return

    def update_context_checking(
        self,
        context_checking_results: dict
    ) -> None:

        self.info.context = self._format_context_checking(context_checking_results)

        return

    def render(
        self
    ) -> None:
        datacard_text = Path(self.card_path).read_text(encoding="utf-8")
        template = Template(datacard_text)

        rendered = template.render(
            general_statistics=self.info.general_statistics,
            complexity_statistics=self.info.complexity_statistics,
            feature_statistics=self.info.feature_statistics,
            missing_count_per_feature=self.info.missing_count_per_feature,
            imputation_methods=self.info.imputation_methods,
            method_comparison=self.info.method_comparison,
            context = self.info.context
        )

        Path(self.card_path).write_text(rendered, encoding="utf-8")
        return
