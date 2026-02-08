import os
import shutil
import pandas as pd
from jinja2 import Template
from pathlib import Path

from src.curatedata.profiling.statistics import fetch_statistics
from src.curatedata.profiling.models import DatasetStatistics

class DataCard():
    """
    Docstring for DataCard
    """

    def __init__(
        self,
        dataset_name: str,
        card_path: str = None,
        save_path: str = "output"
    ):
        self.dataset_name = dataset_name
        self.save_path = save_path

        os.makedirs(save_path, exist_ok=True)

        if card_path is None:
            self.card_path = self._create_card(save_path)
        else:
            self.card_path = card_path

    def _create_card(
        self,
        save_path: str
    ):
        return os.path.join(save_path,"data_card_" + self.dataset_name + ".md")
        
    def _format_general_overview(
        self,
        target: str,
        stats: DatasetStatistics
    ) -> str:
        
        general_statistics = str()
        general_statistics += f"Nº rows | {stats.n_rows}\n"
        general_statistics += f"Nº features | {stats.n_features}\n"
        if target is not None:
            general_statistics += f"Nº classes | {stats.n_classes}\n"
        general_statistics += f"Nº missing instances | {stats.missing_values_count}\n% of missing instances | {round(stats.missing_values_percentage,2)}\n"
        general_statistics += f"Nº duplicate rows | {stats.duplicate_rows_count}\n% of duplicate rows | {round(stats.duplicate_rows_percentage,2)}\n"

        return general_statistics
    
    def _format_complexity_overview(self,
        target: str,
        stats: DatasetStatistics
    ) -> str:
        complexity_overview = str()
        if target is not None:
            for metric, value in stats.complexity_metrics.items():
                complexity_overview += f"{metric} | {round(value,2)}\n"

        return complexity_overview

    def _format_feature_statistics(
        self,
        stats: DatasetStatistics
    ) -> str:
        
        list_of_statistics = ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "mode"]

        feature_statistics = "Statistic"
        aux_str = "\n ---"
        for feature in stats.feature_types.keys():
            feature_statistics += f" | {feature}"
            aux_str += " | ---"
        feature_statistics += aux_str + "\n"
        for stat in list_of_statistics:
            aux_str = stat
            if stat == "count":
                for feature in stats.feature_types.keys():
                    aux_str += " | " + str(stats.n_rows - stats.missing_values_count_per_feature[feature])
            elif stat == "mode":
                for feature in stats.feature_types.keys():
                    if feature in stats.categorical_summary.keys():
                        aux_str += " | " + str(stats.categorical_summary[feature]["Mode"])
                    else:
                        aux_str += " | " + "N/A"
            else:
                for feature in stats.feature_types.keys():
                    if feature in stats.numeric_summary.keys():
                        aux_str += " | " + str(round(stats.numeric_summary[feature][stat],2))
                    else:
                        aux_str += " | " + "N/A"
            feature_statistics += aux_str + "\n"
        

        return feature_statistics

    def update_overview(
        self,
        dataset: pd.DataFrame,
        target: str
    ) -> None:
        datacard_text = Path(os.path.join("src","curatedata","resources","data_card_template_test.md")).read_text(encoding='utf-8')
        template = Template(datacard_text)

        stats = fetch_statistics(dataset, target)

        rendered = template.render(
            general_statistics=self._format_general_overview(target,stats),
            complexity_statistics=self._format_complexity_overview(target,stats),
            feature_statistics=self._format_feature_statistics(stats)
        )

        Path(self.card_path).write_text(rendered, encoding="utf-8")


        return