"""
Module to define the DataCard class for dataset documentation.
"""

import json
import os
import shutil
import subprocess
import pandas as pd
from jinja2 import Template
from pathlib import Path
from typeguard import typechecked

from src.curatedata.profiling.statistics import fetch_statistics
from .models import DatacardInfo

class DataCard():
    """
    Class to create and manage a data card for dataset documentation.
    Planned structure (According to Data Card Playbook sections):
        - update_summary;
        - update_authorship;
        - update_dataset_overview;
        - update_example_data_points;
        - update_motivations_and_intentions;
        - update_access_retention_and_wipeout;
        - update_provenance;
        - update_human_and_other_sensitive_attributes;
        - update_extended_use;
        - update_transformations;
        - update_annotations_and_labeling;
        - update_validation_types;
        - update_sampling_methods;
        - update_known_applications_and_benchmarks;
        - update_terms_of_art;
        - update_reflections_on_data.
    All of them will receive a Dictionary with the information to be added / updated in the card,
    and will be responsible for formatting it and adding it to the card info.
    """

    @typechecked
    def __init__(
        self,
        dataset_name: str,
        card_path: str | None = None,
        save_path: str = "output"
    ):
        self.dataset_name = dataset_name
        self.save_path = save_path
        self.stats = None

        self.info = DatacardInfo(
            dataset_name = "N/A",
            summary= "N/A",
            dataset_link = "N/A",
            data_card_authors = "N/A",
            data_subjects = "N/A",
            dataset_snapshot = "N/A",
            content_description = "N/A",
            complexity_overview = "N/A",
            descriptive_statistics = "N/A"
            # general_statistics = "",
            # complexity_statistics = "",
            # feature_statistics = "",
            # missing_count_per_feature = "",
            # imputation_methods = "",
            # method_comparison = "",
            # context = ""
        )

        os.makedirs(save_path, exist_ok=True)

        if card_path is None:
            self.card_path = self._create_card(save_path)
        else:
            self.card_path = card_path

    ############################
    #         Helpers          #
    ############################

    @typechecked
    def _create_card(
        self,
        save_path: str
    ):
        card_path = os.path.join(save_path,"data_card_" + self.dataset_name + ".md")
        copy_path = os.path.join("src","curatedata","resources","data_card_template.md")
        shutil.copyfile(copy_path, card_path)

        return card_path

    @typechecked
    def _format_general_overview(
        self,
        overview_info: dict
    ) -> str:

        general_statistics = "Category | Data\n--- | ---\n"
        if "size_of_dataset" in overview_info:
            general_statistics += f"Size of dataset | {overview_info['size_of_dataset']}\n"
        general_statistics += f"Nº rows | {overview_info['number_of_rows']}\n"
        general_statistics += f"Nº features | {overview_info['number_of_features']}\n"
        if "number_of_classes" in overview_info:
            general_statistics += f"Nº classes | {overview_info['number_of_classes']}\n"
        general_statistics += f"Nº missing cells | {overview_info['missing_values_count']}\n"
        general_statistics += f"% of missing cells | {overview_info['missing_values_percentage']}\n"
        general_statistics += f"Nº duplicate rows | {overview_info['duplicate_rows_count']}\n"
        general_statistics += f"% of duplicate rows | {overview_info['duplicate_rows_percentage']}\n"
        if "caption" in overview_info:
            general_statistics += f"**Above:** {overview_info['caption']} \n"
        if "notes" in overview_info:
            general_statistics += f"**Additional Notes:** {overview_info['notes']} \n"

        return general_statistics

    @typechecked
    def _format_complexity_overview(
        self,
        target: str
    ) -> str:
        complexity_overview = ""
        if target is not None and self.stats.complexity_metrics is not None:
            for metric, value in self.stats.complexity_metrics.items():
                complexity_overview += f"{metric} | {round(value,2)}\n"

        return complexity_overview

    @typechecked
    def _format_feature_statistics(
        self,
        features: dict
    ) -> str:

        feature_statistics = "Statistic"
        aux_str = "\n ---"
        for feature in features.keys():
            feature_statistics += f" | {feature}"
            aux_str += " | ---"
        feature_statistics += aux_str + "\n"

        list_of_statistics = ["count", "mean", "std", "min", "25%", "50%", "75%", "max", "mode"]

        for stat in list_of_statistics:
            feature_statistics += f"{stat}"
            for feature in features.keys():
                if stat in features[feature].keys():
                    feature_statistics += f" | {features[feature][stat]}"
                else:
                    feature_statistics += " | N/A"
            feature_statistics += "\n"

        return feature_statistics

    @typechecked
    def _format_missing_data_per_feature(
        self
    ) -> str:
        missing_data_per_feature = ""
        for feature in self.stats.feature_types.keys():
            missing_data_per_feature += f"""{feature} | \
                                        {self.stats.missing_values_count_per_feature[feature]} | \
                                        {round(self.stats.missing_values_percentage_per_feature[feature],2)}\n"""

        return missing_data_per_feature

    @typechecked
    def _format_imputers(
        self,
        imputers: list
    ) -> str:
        imputation_methods = ""
        for imputer in imputers:
            imputation_methods += f"- {imputer}: more info\n"

        return imputation_methods

    @typechecked
    def _format_missing_data_comparison(
        self,
        pareto_path: str,
        performance_path: str
    ) -> str:
        comparison = f"""![Pareto Curve]({pareto_path})\n \
                         ![Performance Comparison]({performance_path})\n"""
        return comparison

    @typechecked
    def _format_context_checking(self, context_checking_results: dict) -> str:
        context_str = """<div style="display: flex; flex-direction: column; gap: 24px;">"""
        
        for pattern_desc, pattern_info in context_checking_results.items():
            if pattern_info["occurrence"] == "COMMON":
                color = "#2ca24c"
            elif pattern_info["occurrence"] == "UNCOMMON":
                color = "#e6a23c"
            elif pattern_info["occurrence"] == "RARE":
                color = "#e83838"
            else:
                raise ValueError(f"Unknown occurrence type: {pattern_info["occurrence"]}")

            context_str += """<div style="display: flex; align-items: center; gap: 20px;">"""

            context_str += f"""<div style="
                min-width: 120px;
                height: 120px;
                border: 4px solid {color};
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                color: {color};
                font-weight: bold;
                font-size: 20px;">
                {pattern_info["occurrence"]}
            </div>"""

            context_str += """<div style="display: flex; flex-direction: column; gap: 4px;">"""
            context_str += f"""<h3 style="margin: 0;">{pattern_desc}</h3>"""
            context_str += f"""<p style="margin: 0;">Count: {pattern_info["count"]}</p>"""
            context_str += f"""<p style="margin: 0;">Percentage: {round(pattern_info["percentage"], 2)}%</p>"""
            context_str += f"""<p style="margin: 0;">Features: {", ".join(pattern_info["features"])}</p>"""
            if pattern_info["matching_rows"]:
                headers = pattern_info["matching_rows"][0].keys()
                context_str += """<details style="margin-top: 6px;">"""
                context_str += """<summary style="cursor: pointer; font-weight: bold;">Matching Rows (up to 5)</summary>"""
                context_str += """<table style="border-collapse: collapse; margin-top: 6px; font-size: 13px;">"""
                
                context_str += "<tr>"
                for col in headers:
                    context_str += f"""<th style="border: 1px solid #555; padding: 4px 10px; text-align: left; background-color: #2a2a2a;">{col}</th>"""
                context_str += "</tr>"
                
                for row in pattern_info["matching_rows"]:
                    context_str += "<tr>"
                    for val in row.values():
                        context_str += f"""<td style="border: 1px solid #555; padding: 4px 10px;">{val}</td>"""
                    context_str += "</tr>"
                
                context_str += "</table>"
                context_str += "</details>"
            context_str += "</div>"

            context_str += "</div>"
        
        context_str += "</div>"
    
        return context_str

    def _format_data_card_authors(
            self,
            authors: list
        ) -> str:
        authors_str = ""
        for author in authors:
            authors_str += f"- **{author['name']}, {author['team']}**: {author['role']}\n"
        return authors_str

    #############################
    #         Updating          #
    #############################

    def update_summary(
            self,
            summary_info: dict
        ) -> None:
        """
        Update the summary section of the data card with the provided information.
        The summary_info dictionary should follow the following structure:
        ```
        {
            "dataset_name": str,
            "summary": str (Limit 200 words),
            "dataset_link": str,
            "data_card_authors": [
                {
                    "name": str,
                    "team": str,
                    "role": str (Owner / Contributor / Manager)
                },
                ...]
        }
        ```
        """
        if "dataset_name" in summary_info:
            self.info.dataset_name = summary_info["dataset_name"]
        if "summary" in summary_info:
            self.info.summary = summary_info["summary"]
        if "dataset_link" in summary_info:
            self.info.dataset_link = summary_info["dataset_link"]
        if "data_card_authors" in summary_info:
            self.info.data_card_authors = self._format_data_card_authors(
                summary_info["data_card_authors"]
            )

    def update_authorship(
            self,
            authorship_info: dict
        ) -> None:
        pass

    def update_dataset_overview(
            self,
            dataset_overview_info: dict
        ) -> None:
        """
        Update the Dataset Overview section of the data card with the provided information.
        The dataset_overview_info dictionary should follow the following structure:
        ```
        {
            "data_subjects": list[str],
            "dataset_snapshot": {
                "size_of_dataset": str,
                "number_of_rows": str,
                "number_of_features": str,
                "number_of_classes": str (if applicable),
                "missing_values_count": str,
                "missing_values_percentage": str,
                "duplicate_rows_count": str,
                "duplicate_rows_percentage": str,
                "caption": str (Optional),
                "notes": str (Optional)
            }
            "content_description": {
                "description": str,
                "notes": str (Optional)
            },
            "complexity_overview": {
                "metrics": {
                    "metric_name": float,
                    ...
                },
                "caption": str (Optional),
                "notes": str (Optional)
            },
            "descriptive_statistics": {
                "features": {
                    "feature_name": {
                        "count": str,
                        "mean": str,
                        "std": str,
                        "min": str,
                        "25%": str,
                        "50%": str,
                        "75%": str,
                        "max": str,
                        "mode": str
                    },
                    ...
                },
                "caption": str (Optional),
                "notes": str (Optional)
            },
            "sensitivity_types": list[str],
            "fields_with_sensitive_data": list[str],
            ################
            # NOT COMPLETE #
            ################
        }
        ```
        """

        if "data_subjects" in dataset_overview_info:
            self.info.data_subjects = "\n - ".join(dataset_overview_info["data_subjects"])
        if "dataset_snapshot" in dataset_overview_info:
            self.info.dataset_snapshot = self._format_general_overview(
                dataset_overview_info["dataset_snapshot"]
            )
        if "content_description" in dataset_overview_info:
            aux_str = dataset_overview_info["content_description"]["description"] + "\n\n"
            if "notes" in dataset_overview_info["content_description"]:
                aux_str += f"**Additional Notes:** {dataset_overview_info['content_description']['notes']}\n"
            self.info.content_description = aux_str
        if "complexity_overview" in dataset_overview_info:
            self.info.complexity_overview = self._format_complexity_overview(
                dataset_overview_info["complexity_overview"]["metrics"]
            )
        if "descriptive_statistics" in dataset_overview_info:
            self.info.descriptive_statistics = self._format_feature_statistics(
                dataset_overview_info["descriptive_statistics"]["features"]
            )

        pass

    def update_example_data_points(
            self,
            example_data_points_info: dict
        ) -> None:
        pass

    def update_motivations_and_intentions(
            self,
            motivations_and_intentions_info: dict
        ) -> None:
        pass

    def update_access_retention_and_wipeout(
            self,
            access_retention_and_wipeout_info: dict
        ) -> None:
        pass

    def update_provenance(
            self,
            provenance_info: dict
        ) -> None:
        pass

    def update_human_and_other_sensitive_attributes(
            self,
            human_and_other_sensitive_attributes_info: dict
        ) -> None:
        pass

    def update_extended_use(
            self,
            extended_use_info: dict
        ) -> None:
        pass

    def update_transformations(
            self,
            transformations_info: dict
        ) -> None:
        pass

    def update_annotations_and_labeling(
            self,
            annotations_and_labeling_info: dict
        ) -> None:
        pass

    def update_validation_types(
            self,
            validation_types_info: dict
        ) -> None:
        pass

    def update_sampling_methods(
            self,
            sampling_methods_info: dict
        ) -> None:
        pass

    def update_known_applications_and_benchmarks(
            self,
            known_applications_and_benchmarks_info: dict
        ) -> None:
        pass

    def update_terms_of_art(
            self,
            terms_of_art_info: dict
        ) -> None:
        pass

    def update_reflections_on_data(
            self,
            reflections_on_data_info: dict
        ) -> None:
        pass

    ############################
    #       Finalising         #
    ############################

    @typechecked
    def render(
        self
    ) -> None:
        self._create_card(self.save_path)
        datacard_text = Path(self.card_path).read_text(encoding="utf-8")
        template = Template(datacard_text)

        rendered = template.render(
            dataset_name = self.info.dataset_name,
            summary= self.info.summary,
            dataset_link = self.info.dataset_link,
            data_card_authors = self.info.data_card_authors,
            data_subjects = self.info.data_subjects,
            dataset_snapshot = self.info.dataset_snapshot,
            content_description = self.info.content_description,
            complexity_overview = self.info.complexity_overview,
            descriptive_statistics = self.info.descriptive_statistics
        )

        Path(self.card_path).write_text(rendered, encoding="utf-8")
        return

    @typechecked
    def compile_card(self) -> str:
        output_html = Path(self.save_path) / f"{self.dataset_name}.html"
        subprocess.run(
            ["node", "convert.js", str(Path(self.card_path).resolve()), str(output_html.resolve())],
            cwd=Path("src/curatedata/dataset_documentation/card-builder"),
            check=True,
            shell=True
        )

        dist = Path("src/curatedata/dataset_documentation/card-builder") / "dist"
        css = (dist / "card-default.css").read_text(encoding="utf-8")
        builder_js = (dist / "card-builder.js").read_text(encoding="utf-8")
        interactions_js = (dist / "card-interactions.js").read_text(encoding="utf-8")

        html = output_html.read_text(encoding="utf-8")
        html = html.replace(
            '<link rel="stylesheet" href="dist/card-default.css">',
            f'<style>{css}</style>'
        )
        html = html.replace(
            '<script src="dist/card-builder.js"></script>',
            f'<script>{builder_js}</script>'
        )
        html = html.replace(
            '<script src="dist/card-interactions.js"></script>',
            f'<script>{interactions_js}</script>'
        )

        output_html.write_text(html, encoding="utf-8")
        return html


if __name__ == "__main__":
    from src.curatedata.utils.load_data import load_dataset
    from src.curatedata.utils.preprocessing import preprocess_data
    # Example usage
    df = load_dataset("datasets/bccoimbra.csv")
    x, y = preprocess_data(df)
    df = pd.concat([x, y], axis=1)
    df.columns = df.columns
    card = DataCard(dataset_name="bccoimbra")
    card.update_overview(df, df.columns[-1])
    card.render()
    card.compile_card()
