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
        card_path = os.path.join(save_path,"data_card_" + self.dataset_name + ".md")
        shutil.copyfile(os.path.join('src','curatedata','resources','data_card_template_test.md'), card_path)

        return card_path
        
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
        general_statistics += f"Nº missing instances | {stats.missing_values_count}\n% of missing instances | {stats.missing_values_percentage}\n"
        general_statistics += f"Nº duplicate rows | {stats.duplicate_rows_count}\n% of duplicate rows | {stats.duplicate_rows_percentage}\n"
        if target is not None:
            for metric, value in stats.complexity_metrics.items():
                general_statistics += f"{metric} | {round(value,2)}\n"

        return general_statistics
        
    def _format_feature_statistics(
        self,
        stats: DatasetStatistics
    ) -> str:
        
        feature_statistics = "Statistic"
        aux_str = "\n ---"
        for feature in stats.feature_types.keys():
            feature_statistics += f" | {feature}"
            aux_str += " | ---"
        feature_statistics += aux_str + "\n"
        feature_statistics += "count "
        ###
        feature_statistics += " | ".join(
            str(stats.n_rows - stats.missing_values_count_per_feature[feature])
            for feature in stats.feature_types.keys()
        ) + "\n"
        ###
        

        return feature_statistics

    def update_overview(
        self,
        dataset: pd.DataFrame,
        target: str
    ) -> None:
        datacard_text = Path(self.card_path).read_text(encoding='utf-8')
        template = Template(datacard_text)

        stats = fetch_statistics(dataset, target)

        rendered = template.render(
            general_statistics=self._format_general_overview(target,stats),
            feature_statistics=self._format_feature_statistics(stats)
        )

        Path(self.card_path).write_text(rendered, encoding="utf-8")
        return