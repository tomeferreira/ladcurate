"""
Module to define the DataCard class for dataset documentation.
"""
import os
import json
import subprocess
import nh3
from pathlib import Path
from typeguard import typechecked

from src.curatedata.utils.helpers import sort_patterns_by_occurrence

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

        self.markdown={
            "summary": "",
            "authorship": "",
            "dataset_overview": "",
            "example_of_data_points": "",
            "motivations_intentions": "",
            "access_retention_wipeout": "",
            "provenance": "",
            "human_and_other_sensitive_attributes": "",
            "extended_use": "",
            "transformations": "",
            "annotations_labeling": "",
            "validation_types": "",
            "sampling_methods": "",
            "known_applications_benchmarks": "",
            "terms_of_art": "",
            "reflections_on_data": ""
        }

        os.makedirs(save_path, exist_ok=True)

        if card_path is None:
            self.card_path = os.path.join(save_path,"data_card_" + self.dataset_name + ".md")
        else:
            self.card_path = card_path

    ############################
    #         Helpers          #
    ############################

    @typechecked
    def _sanitize_card_json(self, card_json: dict) -> dict:
        return {
            self._sanitize_value(k): self._sanitize_value(v)
            for k, v in card_json.items()
        }

    def _sanitize_value(self, value):
        if isinstance(value, dict):
            return self._sanitize_card_json(value)
        elif isinstance(value, list):
            return [self._sanitize_value(item) for item in value]
        elif isinstance(value, str):
            return nh3.clean(value, tags=set())
        elif isinstance(value, (int, float, bool)) or value is None:
            return value
        else:
            raise ValueError(f"Unexpected type in card JSON: {type(value)}")

    @typechecked
    def _format_general_overview(
        self,
        overview_info: dict
    ) -> str:

        general_stats = "Category | Data\n--- | ---\n"
        if "size_of_dataset" in overview_info:
            general_stats += f"Size of dataset | {overview_info['size_of_dataset']}\n"
        general_stats += f"Nº rows | {overview_info['number_of_rows']}\n"
        general_stats += f"Nº features | {overview_info['number_of_features']}\n"
        if "number_of_classes" in overview_info:
            general_stats += f"Nº classes | {overview_info['number_of_classes']}\n"
        general_stats += f"Nº missing cells | {overview_info['missing_values_count']}\n"
        general_stats += f"% of missing cells | {overview_info['missing_values_percentage']}\n"
        general_stats += f"Nº duplicate rows | {overview_info['duplicate_rows_count']}\n"
        general_stats += f"% of duplicate rows | {overview_info['duplicate_rows_percentage']}\n"

        return general_stats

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
            missing_data_per_feature += (
                f"{feature} | "
                f"{self.stats.missing_values_count_per_feature[feature]} | "
                f"{round(self.stats.missing_values_percentage_per_feature[feature],2)}\n"
            )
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
    def _format_patterns(self, patterns: list) -> str:
        sorted_items = sort_patterns_by_occurrence(patterns)

        found = [item for item in sorted_items if item["matching_rows"]]
        not_found = [item for item in sorted_items if not item["matching_rows"]]

        counter = 0
        context_str = ""

        for group_title, group in [
            ("Patterns found in dataset", found), ("Patterns not found in dataset", not_found)
        ]:
            if not group:
                continue

            context_str += f"<b style='margin-top: 32px;'>{group_title}</b>\n"
            context_str += "<div style='display: flex; flex-direction: column; gap: 24px;'>"

            for pattern_info in group:
                if pattern_info["occurrence"] == "FREQUENT":
                    color = "#2ca24c"
                elif pattern_info["occurrence"] == "INFREQUENT":
                    color = "#e83838"
                else:
                    raise ValueError(f"Unknown occurrence type: {pattern_info['occurrence']}")
                context_str += "<div style='display: flex; align-items: center; gap: 20px;'>"
                context_str += (
                    "<div style='\n"
                    "min-width: 120px;\n"
                    "height: 120px;\n"
                    f"border: 4px solid {color};\n"
                    "border-radius: 50%;\n"
                    "display: flex;\n"
                    "align-items: center;\n"
                    "justify-content: center;\n"
                    f"color: {color};\n"
                    "font-weight: bold;\n"
                    "font-size: 20px;'>\n"
                    f"{pattern_info['occurrence']}\n"
                    "</div>\n"
                )
                context_str += "<div style='display: flex; flex-direction: column; gap: 4px;'>"
                context_str += (f"<h3 style='margin: 0;'><b>Pattern {counter+1}:</b> "
                                f"{pattern_info["description"]}</h3>")
                context_str += f"<p style='margin: 0;'>Count: {pattern_info['count']}</p>"
                context_str += (
                        "<p style='margin: 0;'>"
                        f"Percentage: {round(pattern_info["percentage"], 2)}%"
                        "</p>"
                    )
                context_str += (
                    "<p style='margin: 0;'>"
                    f"Features: {', '.join(pattern_info['features'])}</p>"
                )
                if pattern_info["matching_rows"]:
                    headers = pattern_info["matching_rows"][0].keys()
                    context_str += "<details style='margin-top: 6px;'>"
                    context_str += (
                        "<summary style='cursor: pointer; font-weight: bold;'>"
                        "Matching Rows (up to 5)</summary>"
                    )
                    context_str += (
                        "<table style='border-collapse: collapse; "
                        "margin-top: 6px; font-size: 13px;'>"
                    )
                    context_str += "<tr>"
                    for col in headers:
                        context_str += (
                            "<th style='border: 1px solid #555; "
                            "padding: 4px 10px; text-align: left;"
                            f"background-color: #2a2a2a;'>{col}</th>"
                        )
                    context_str += "</tr>"
                    for row in pattern_info["matching_rows"]:
                        context_str += "<tr>"
                        for val in row.values():
                            context_str += (
                                "<td style='border: 1px solid #555; padding: 4px 10px;'>"
                                f"{val}</td>"
                            )
                        context_str += "</tr>"
                    context_str += "</table>"
                    context_str += "</details>"
                context_str += "</div>"
                context_str += "</div>"
            context_str += "</div>\n\n"

        return context_str

    def _format_data_card_authors(
            self,
            authors: list
        ) -> str:
        authors_str = ""
        for author in authors:
            authors_str += f"- **{author['name']}, {author['team']}**: {author['role']}\n"
        return authors_str

    ###################################
    #         Updating Parts          #
    ###################################

    def update_summary(
            self,
            summary_info: dict
        ) -> None:
        """
        Update the summary section of the data card with the provided information.
        """
        parts = []

        if "dataset_name" in summary_info:
            parts.append(f"# {summary_info['dataset_name']}\n")
        if "dataset_description" in summary_info:
            parts.append(f"{summary_info['dataset_description']}\n\n")
        if "dataset_link" in summary_info:
            parts.append(
                "#### Dataset Link:\n"
                "<!-- info: Provide a link to the dataset: -->\n"
                "<!-- width: half -->\n"
            )
            if summary_info["dataset_link"] == "":
                parts.append("N/A\n\n")
            else:
                parts.append(f"{summary_info['dataset_link']}\n\n")
        if "datacard_authors" in summary_info:
            parts.append(
                "#### Datacard Author(s):\n"
                "<!-- info: Select **one role per** Data Card Author:\n\n"
                "(Usage Note: Select the most appropriate choice to describe the author's role"
                "in creating the Data Card.) -->\n"
                "<!-- width: half -->\n"
            )
            if len(summary_info["datacard_authors"]) == 0:
                parts.append("N/A")
            else:
                parts.append(self._format_data_card_authors(summary_info["datacard_authors"]))
            parts.append("\n\n")
        self.markdown["summary"] = "".join(parts)

    def update_authorship(
            self,
            authorship_info: dict
        ) -> None:
        if not authorship_info["display"]:
            self.markdown["authorship"] = ""
            return

        parts = []
        parts.append("## Authorship\n\n")

        if "publishers" in authorship_info:
            parts.append("### Publishers\n\n")
            parts.append("#### Publishing Organization(s)\n")
            parts.append("<!-- scope: telescope -->\n"
                         "<!-- info: Provide the names of the institution or organization "
                         "responsible for publishing the dataset: -->\n")
            parts.append(",".join(authorship_info["publishers"]["publishing_organizations"])
                         if len(authorship_info["publishers"]["publishing_organizations"]) > 0
                         else "N/A")
            parts.append("\n\n")
            parts.append("#### Industry Type(s)\n")
            parts.append("<!-- scope: periscope -->\n"
                         "<!-- info: Select **all applicable** industry types to which the "
                         "publishing organizations belong: -->\n")
            if len(authorship_info["publishers"]["industry_types"].keys()) == 0:
                parts.append("N/A\n\n")
            else:
                for industry_type, details in authorship_info["publishers"]["industry_types"].items():
                    if details != "":
                        parts.append(f"- {industry_type}: {details}\n")
                    else:
                        parts.append(f"- {industry_type}\n")
            parts.append("\n\n")
            parts.append("#### Contact Detail(s)\n")
            parts.append("<!-- scope: microscope -->\n"
                         "<!-- info: Provide publisher contact details: -->\n")
            authorship_contact_details = authorship_info["publishers"]["contact_details"]
            parts.append(f"- **Publishing POC:** {authorship_contact_details['publishing_poc']}\n"
                         f"- **Affiliation:** {authorship_contact_details['affiliation']}\n"
                         f"- **Contact:** {authorship_contact_details['contact']}\n"
                         f"- **Mailing List:** {authorship_contact_details['mailing_list']}\n"
                         f"- **Website:** {authorship_contact_details['website']}\n")
        if "dataset_owners" in authorship_info:
            parts.append("### Dataset Owner(s)\n\n")
            parts.append("#### Team(s)\n")
            parts.append("<!-- scope: telescope -->\n"
                         "<!-- info: Provide the names of the groups or "
                         "team(s) that own the dataset: -->\n")
            parts.append(",".join(authorship_info["dataset_owners"]["teams"])
                         if len(authorship_info["dataset_owners"]["teams"]) > 0
                         else "N/A")
            parts.append("\n\n")
            parts.append("#### Contact Detail(s)\n")
            parts.append("<!-- scope: periscope -->\n"
                         "<!-- info: Provide pathways to contact dataset owners: -->\n")
            owners_contact_details = authorship_info["dataset_owners"]["contact_details"]
            parts.append(f"- **Dataset Owner(s):** {",".join(owners_contact_details['dataset_owners'])}\n"
                         f"- **Affiliation:** {owners_contact_details['affiliation']}\n"
                         f"- **Contact:** {owners_contact_details['contact']}\n"
                         f"- **Group Email:** {owners_contact_details['group_email']}\n"
                         f"- **Website:** {owners_contact_details['website']}\n")
            parts.append("\n\n")
            parts.append("#### Author(s)\n")
            parts.append("<!-- scope: microscope -->\n"
                         "<!-- info: Provide the details of all authors "
                         "associated with the dataset: -->\n")
            if len(authorship_info["dataset_owners"]["authors"]) == 0:
                parts.append("N/A\n")
            else:
                for author in authorship_info["dataset_owners"]["authors"]:
                    parts.append(f"- {author['name']}, {author['title']}, "
                                 f"{author['affiliation']}, {author['year']}\n")
            parts.append("\n\n")
        if "funding_sources" in authorship_info:
            parts.append("### Funding Source(s)\n\n")
            parts.append("#### Institution(s)\n")
            parts.append("<!-- scope: telescope -->\n"
                         "<!-- info: Provide the names of the funding institution(s): -->\n")
            if len(authorship_info["funding_sources"]["institutions"]) == 0:
                parts.append("N/A\n")
            else:
                for institution in authorship_info["funding_sources"]["institutions"]:
                    parts.append(f"- {institution}\n")
            parts.append("\n\n")
            parts.append("#### Funding or Grant Summary(ies)\n")
            parts.append("<!-- scope: periscope -->\n"
                         "<!-- info: Provide a short summary of "
                         "programs or projects that may have funded"
                         "the creation, collection, or curation of the dataset. -->\n")
            parts.append(f"{authorship_info['funding_sources']['funding_or_grant_summaries']}\n\n")
            if authorship_info['funding_sources']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {authorship_info['funding_sources']['notes']}\n\n"
                )

        self.markdown["authorship"] = "".join(parts)

    def update_dataset_overview(
            self,
            dataset_overview_info: dict
        ) -> None:
        if not dataset_overview_info["display"]:
            self.markdown["dataset_overview"] = ""
            return

        parts = []
        parts.append("## Dataset Overview\n\n")

        if "data_subjects" in dataset_overview_info:
            parts.append(
                "#### Data Subject(s):\n"
                "<!-- scope: telescope -->\n"
                "<!-- info: Select ***all applicable**** "
                "subjects contained the dataset: -->\n"
                )
            if len(dataset_overview_info["data_subjects"]) == 0:
                parts.append("N/A\n\n")
            else:
                for subject in dataset_overview_info["data_subjects"]:
                    parts.append(f"- {subject}\n")
                parts.append("\n\n")
        if "dataset_snapshot" in dataset_overview_info:
            parts.append(
                "#### Dataset Snapshot:\n"
                "<!-- scope: periscope -->\n"
                "<!-- info: Provide a snapshot of the dataset:<br><br>"
                "(Use the additional notes to include relevant information, "
                "considerations, and links to table(s) with"
                "more detailed breakdowns.) -->\n"
                f"{self._format_general_overview(
                    dataset_overview_info['dataset_snapshot']
                )}"
            )
            if "caption" in dataset_overview_info["dataset_snapshot"] \
                and dataset_overview_info["dataset_snapshot"]["caption"] != "":
                parts.append(
                    f"**Above:** "
                    f"{dataset_overview_info['dataset_snapshot']['caption']} \n\n"
                )
            if "notes" in dataset_overview_info["dataset_snapshot"] \
                and dataset_overview_info["dataset_snapshot"]["notes"] != "":
                parts.append(
                    f"**Additional Notes:** "
                    f"{dataset_overview_info['dataset_snapshot']['notes']} \n\n"
                )

        if "content_description" in dataset_overview_info:
            parts.append(
                "#### Content Description:\n"
                "<!-- scope: microscope -->\n"
                "<!-- info: Provide a short description "
                "of the content in a data point: -->\n"
            )
            if dataset_overview_info["content_description"]["description"] == "":
                parts.append("N/A\n\n")
            else:
                parts.append(f"{dataset_overview_info['content_description']['description']}\n\n")
            if "notes" in dataset_overview_info["content_description"] \
                and dataset_overview_info["content_description"]["notes"] != "":
                parts.append(
                    f"**Additional Notes:** "
                    f"{dataset_overview_info['content_description']['notes']}\n"
                )

        if "patterns" in dataset_overview_info and len(dataset_overview_info["patterns"]) > 0:
            parts.append(
                "#### Notable Patterns in the Data:\n"
                "<!-- width: full -->\n"
                f"{self._format_patterns(dataset_overview_info["patterns"])}\n"
            )

        if "description_statistics" in dataset_overview_info:
            parts.append(
                "#### Descriptive Statistics:\n"
                "<!-- width: full -->\n"
                "<!-- info: Provide basic descriptive statistics for each field.\n\n"
                "Use additional notes to capture any other relevant information or"
                "considerations.\n\n"
                "Usage Note: Some statistics will be relevant for numeric data, for not for"
                "strings. -->\n"
                f"{self._format_feature_statistics(
                    dataset_overview_info["description_statistics"]["features"]
                )}\n"
            )
            if "caption" in dataset_overview_info["description_statistics"] \
                and dataset_overview_info["description_statistics"]["caption"] != "":
                parts.append(
                    "**Above:** "
                    f"{dataset_overview_info['description_statistics']['caption']} \n\n"
                )
            if "notes" in dataset_overview_info["description_statistics"] \
                and dataset_overview_info["description_statistics"]["notes"] != "":
                parts.append(
                    "**Additional Notes:** "
                    f"{dataset_overview_info['description_statistics']['notes']} \n\n"
                )

        if "sensitivity_of_data" in dataset_overview_info:
            parts.append("### Sensitivity of Data\n\n")
            parts.append("#### Sensitivity Type(s)\n")
            parts.append("<!-- scope: telescope -->\n"
                         "<!-- info: Select ***all applicable*** data "
                         "types present in the dataset: -->\n")

            if len(dataset_overview_info["sensitivity_of_data"]["sensitivity_types"]) == 0:
                parts.append("N/A\n\n")
            else:
                for sensitivity_type in dataset_overview_info["sensitivity_of_data"]["sensitivity_types"]:
                    parts.append(f"- {sensitivity_type}\n")
                parts.append("\n\n")
            parts.append("#### Field(s) with Sensitive Data\n")
            parts.append("<!-- scope: periscope -->\n"
                         "<!-- info: List fields in the dataset that contain S/PII, "
                         "and specify if their collection was intentional or unintentional. -->\n")
            parts.append("**Intentional Collected Sensitive Data**\n\n")
            if len(dataset_overview_info["sensitivity_of_data"]["fields_with_sensitive_data"]["intentionally_collected"]) == 0:
                parts.append("N/A\n\n")
            else:
                parts.append("Field Name | Description\n--- | ---\n")
                for field in dataset_overview_info["sensitivity_of_data"]["fields_with_sensitive_data"]["intentionally_collected"]:
                    parts.append(f"{field['field_name']} | {field['description']}\n")
                parts.append("\n\n")
            parts.append("**Unintentionally Collected Sensitive Data**\n\n")
            if len(dataset_overview_info["sensitivity_of_data"]["fields_with_sensitive_data"]["unintentionally_collected"]) == 0:
                parts.append("N/A\n\n")
            else:
                parts.append("Field Name | Description\n--- | ---\n")
                for field in dataset_overview_info["sensitivity_of_data"]["fields_with_sensitive_data"]["unintentionally_collected"]:
                    parts.append(f"{field['field_name']} | {field['description']}\n")
                parts.append("\n\n")
            if dataset_overview_info['sensitivity_of_data']['fields_with_sensitive_data']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {dataset_overview_info['sensitivity_of_data']['fields_with_sensitive_data']['notes']}\n\n"
                )

            parts.append("#### Security and Privacy Handling\n")
            parts.append("<!-- scope: microscope -->\n"
                         "<!-- info: Summarize the measures or steps to handle "
                         "sensitive data in this dataset.-->\n\n")
            parts.append(f"{dataset_overview_info['sensitivity_of_data']['security_and_privacy_handling']['summary_methods']}\n\n")
            if dataset_overview_info['sensitivity_of_data']['security_and_privacy_handling']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {dataset_overview_info['sensitivity_of_data']['security_and_privacy_handling']['notes']}\n\n"
                )

            parts.append("#### Risk Type(s)\n")
            parts.append("<!-- scope: telescope -->\n"
                         "<!-- info: Select **all applicable** risk types "
                         "presenting from the dataset: -->\n")
            if len(dataset_overview_info["sensitivity_of_data"]["risk_types"]) == 0:
                parts.append("N/A\n\n")
            else:
                for risk_type in dataset_overview_info["sensitivity_of_data"]["risk_types"]:
                    parts.append(f"- {risk_type}\n")
                parts.append("\n\n")

            parts.append("#### Supplemental Link(s)\n")
            parts.append("<!-- scope: periscope -->\n")
            if len(dataset_overview_info["sensitivity_of_data"]["supplemental_links"]) == 0:
                parts.append("N/A\n\n")
            else:
                for link in dataset_overview_info["sensitivity_of_data"]["supplemental_links"]:
                    parts.append(f"- **{link['name']}**: {link['link']}\n")
                parts.append("\n\n")

            parts.append("#### Risk(s) and Mitigation(s)\n")
            parts.append("<!-- scope: microscope -->\n")
            parts.append(
                f"{dataset_overview_info['sensitivity_of_data']['risks_and_mitigations']['summary']}\n\n"
            )
            if len(dataset_overview_info["sensitivity_of_data"]["risks_and_mitigations"]["risk_entries"]) == 0:
                parts.append("N/A\n\n")
            else:
                for risk_entry in dataset_overview_info["sensitivity_of_data"]["risks_and_mitigations"]["risk_entries"]:
                    parts.append(f"- **{risk_entry['type']}:** {risk_entry['description_mitigations']}\n")
                parts.append("\n\n")
            if dataset_overview_info['sensitivity_of_data']['risks_and_mitigations']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {dataset_overview_info['sensitivity_of_data']['risks_and_mitigations']['notes']}\n\n"
                )

        if "dataset_version_and_maintenance" in dataset_overview_info:
            parts.append("### Dataset Version and Maintenance\n\n")
            parts.append("#### Maintenance Status\n")
            parts.append("<!-- scope: telescope -->\n")
            parts.append(
                f"{dataset_overview_info['dataset_version_and_maintenance']['maintenance_status']}\n\n"
            )

            parts.append("#### Version Details\n")
            parts.append("<!-- scope: periscope -->\n")
            version_details = dataset_overview_info['dataset_version_and_maintenance']['version_details']
            parts.append(f"**Current Version:** {version_details['current_version']}\n\n")
            parts.append(f"**Last Updated:** {version_details['last_updated']}\n\n")
            parts.append(f"**Release Date:** {version_details['release_date']}\n\n")

            parts.append("#### Maintenance Plan\n")
            parts.append("<!-- scope: microscope -->\n")
            maintenance_plan = dataset_overview_info['dataset_version_and_maintenance']['maintenance_plan']
            parts.append(f"{maintenance_plan['summary']}\n\n")
            parts.append(f"**Versioning:** {maintenance_plan['versioning']}\n\n")
            parts.append(f"**Updates:** {maintenance_plan['updates']}\n\n")
            parts.append(f"**Errors:** {maintenance_plan['errors']}\n\n")
            parts.append(f"**Feedback:** {maintenance_plan['feedback']}\n\n")
            if maintenance_plan['notes'] != "":
                parts.append(f"**Additional Notes:** {maintenance_plan['notes']}\n\n")

            parts.append("#### Next Planned Update(s)\n")
            parts.append("<!-- scope: periscope -->\n")
            next_planned_updates = dataset_overview_info['dataset_version_and_maintenance']['next_planned_updates']
            parts.append(f"**Version affected:** {next_planned_updates['version_affected']}\n\n")
            parts.append(f"**Next data update:** {next_planned_updates['next_data_update']}\n\n")
            parts.append(f"**Next version:** {next_planned_updates['next_version']}\n\n")
            parts.append(
                f"**Next version update:** {next_planned_updates['next_version_update']}\n\n"
            )

            parts.append("#### Expected Change(s)\n")
            parts.append("<!-- scope: microscope -->\n")
            expected_changes = dataset_overview_info['dataset_version_and_maintenance']['expected_changes']
            parts.append(f"**Updates to Data:** {expected_changes['updates_to_data']}\n\n")
            parts.append(f"**Updates to Dataset:** {expected_changes['updates_to_dataset']}\n\n")
            if expected_changes['notes'] != "":
                parts.append(f"**Additional Notes:** {expected_changes['notes']}\n\n")

        self.markdown["dataset_overview"] = "".join(parts)

    def update_example_data_points(
            self,
            example_data_points_info: dict
        ) -> None:
        if not example_data_points_info["display"]:
            self.markdown["example_of_data_points"] = ""
            return
        parts = []
        parts.append("## Example of Data Points\n\n")

        parts.append("#### Primary Data Modality\n")
        parts.append("<!-- scope: telescope -->\n")
        parts.append(f"{example_data_points_info['primary_data_modality']}\n\n")

        parts.append("#### Sampling of Data Points\n")
        parts.append("<!-- scope: periscope -->\n")
        for link in example_data_points_info["sampling_of_data_points"]:
            if link["label"] != "" and link["url"] != "":
                parts.append(f"- **{link['label']}**: {link['url']}\n")
        parts.append("\n\n")

        parts.append("#### Data Fields")
        parts.append("<!-- scope: microscope -->\n")
        if len(example_data_points_info["data_fields"]["fields"]) == 0:
            parts.append("N/A\n\n")
        else:
            parts.append("Field Name | Field Value | Description\n--- | --- | ---\n")
            for field in example_data_points_info["data_fields"]["fields"]:
                parts.append(
                    f"{field['field_name']} | {field['field_type']} | {field['field_description']}\n"
                )
            parts.append("\n\n")
            if example_data_points_info['data_fields']['caption'] != "":
                parts.append(f"**Above:** {example_data_points_info['data_fields']['caption']}\n\n")
            if example_data_points_info['data_fields']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {example_data_points_info['data_fields']['notes']}\n\n"
                )

        parts.append("#### Typical Data Point\n")
        parts.append("<!-- width: half -->\n")
        if example_data_points_info["typical_data_point"]["example"] != {}:
            parts.append(f"{example_data_points_info['typical_data_point']['summary']}\n\n")
            parts.append(f"{example_data_points_info['typical_data_point']['example']}\n\n")
            if example_data_points_info['typical_data_point']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {example_data_points_info['typical_data_point']['notes']}\n\n"
                )
        else:
            parts.append("N/A\n\n")

        parts.append("#### Atypical Data Point\n")
        parts.append("<!-- width: half -->\n")
        if example_data_points_info["atypical_data_point"]["example"] != {}:
            parts.append(f"{example_data_points_info['atypical_data_point']['summary']}\n\n")
            parts.append(f"{example_data_points_info['atypical_data_point']['example']}\n\n")
            if example_data_points_info['atypical_data_point']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {example_data_points_info['atypical_data_point']['notes']}\n\n"
                )
        else:
            parts.append("N/A\n\n")

        self.markdown["example_of_data_points"] = "".join(parts)

    def update_motivations_and_intentions(
            self,
            motivations_and_intentions_info: dict
        ) -> None:
        if not motivations_and_intentions_info["display"]:
            self.markdown["motivations_intentions"] = ""
            return

        parts = []
        parts.append("## Motivations & Intentions\n\n")

        parts.append("### Motivations\n")
        parts.append("#### Purpose(s)\n")
        parts.append("<!-- scope: telescope -->\n")
        parts.append(f"- {motivations_and_intentions_info['motivations']['purposes']}\n\n")

        parts.append("#### Domain(s) of Application\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(motivations_and_intentions_info["motivations"]["domains_of_application"]) == 0:
            parts.append("N/A\n\n")
        else:
            for i, domain in enumerate(
                motivations_and_intentions_info["motivations"]["domains_of_application"]
            ):
                parts.append(
                    f"`{domain}`, " \
                    if i < len(motivations_and_intentions_info["motivations"]["domains_of_application"])-1 \
                    else f"`{domain}`\n\n"
                )
            parts.append("\n\n")

        parts.append("#### Motivating Factor(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(motivations_and_intentions_info["motivations"]["motivating_factors"]) == 0:
            parts.append("N/A\n\n")
        else:
            for factor in motivations_and_intentions_info["motivations"]["motivating_factors"]:
                parts.append(f"- {factor}\n")
            parts.append("\n\n")

        parts.append("### Intended Use\n")
        parts.append("#### Dataset Use(s)\n")
        parts.append("<!-- scope: telescope -->\n")
        parts.append(f"{motivations_and_intentions_info['intended_use']['dataset_uses']}\n\n")

        parts.append("#### Suitable Use Case(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(motivations_and_intentions_info["intended_use"]["suitable_use_cases"]["cases"]) == 0:
            parts.append("N/A\n\n")
        else:
            for use_case in motivations_and_intentions_info["intended_use"]["suitable_use_cases"]["cases"]:
                parts.append(f"- **{use_case["name"]}:** {use_case["summary"]}\n")
            parts.append("\n\n")
        if motivations_and_intentions_info['intended_use']['suitable_use_cases']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {motivations_and_intentions_info['intended_use']['suitable_use_cases']['notes']}\n\n"
            )

        parts.append("#### Unsuitable Use Case(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(motivations_and_intentions_info["intended_use"]["unsuitable_use_cases"]["cases"]) == 0:
            parts.append("N/A\n\n")
        else:
            for use_case in motivations_and_intentions_info["intended_use"]["unsuitable_use_cases"]["cases"]:
                parts.append(f"- **{use_case['name']}:** {use_case['summary']}\n")
            parts.append("\n\n")
        if motivations_and_intentions_info['intended_use']['unsuitable_use_cases']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {motivations_and_intentions_info['intended_use']['unsuitable_use_cases']['notes']}\n\n"
            )

        parts.append("#### Research and Problem Space(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        parts.append(
            f"{motivations_and_intentions_info['intended_use']['research_and_problem_spaces']}\n\n"
        )

        parts.append("#### Citation Guidelines\n")
        parts.append("<!-- scope: microscope -->\n")
        parts.append(
            f"{motivations_and_intentions_info['intended_use']['citation_guidelines']['description']}\n\n"
        )
        if motivations_and_intentions_info['intended_use']['citation_guidelines']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {motivations_and_intentions_info['intended_use']['citation_guidelines']['notes']}\n\n"
            )

        self.markdown["motivations_intentions"] = "".join(parts)

    def update_access_retention_and_wipeout(
            self,
            access_retention_and_wipeout_info: dict
        ) -> None:
        if not access_retention_and_wipeout_info["display"]:
            self.markdown["access_retention_wipeout"] = ""
            return

        parts = []
        parts.append("## Access, Retention, & Wipeout\n\n")

        parts.append("### Access\n\n")
        parts.append("#### Access Type\n")
        parts.append("<!-- scope: telescope -->\n")
        parts.append(f"- {access_retention_and_wipeout_info['access']['access_type']}\n\n")

        parts.append("#### Documentation Link(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if access_retention_and_wipeout_info['access']['documentation_links'] == "":
            parts.append("N/A\n\n")
        else:
            parts.append(
                f"- {access_retention_and_wipeout_info['access']['documentation_links']}\n\n"
            )

        parts.append("#### Prerequisite(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if access_retention_and_wipeout_info['access']['prerequisites'] == "":
            parts.append("N/A\n\n")
        else:
            parts.append(f"{access_retention_and_wipeout_info['access']['prerequisites']}\n\n")

        parts.append("#### Policy Link(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if access_retention_and_wipeout_info['access']['policy_links'] == "":
            parts.append("N/A\n\n")
        else:
            parts.append(f"{access_retention_and_wipeout_info['access']['policy_links']}\n\n")

        parts.append("#### Access Control List(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(access_retention_and_wipeout_info['access']['access_control_lists']['lists']) == 0:
            parts.append("N/A\n\n")
        else:
            for acl in access_retention_and_wipeout_info['access']['access_control_lists']['lists']:
                parts.append(f"- **{acl['name']}**: {acl['description']}\n")
            parts.append("\n\n")
        if access_retention_and_wipeout_info['access']['access_control_lists']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {access_retention_and_wipeout_info['access']['access_control_lists']['notes']}\n\n"
            )

        parts.append("### Retention\n\n")
        parts.append("#### Duration\n")
        parts.append("<!-- scope: periscope -->\n")
        parts.append(f"{access_retention_and_wipeout_info['retention']['duration']}\n\n")

        parts.append("#### Policy Summary\n")
        parts.append("<!-- scope: microscope -->\n")
        parts.append(
            f"**Retention Plan ID:** {access_retention_and_wipeout_info['retention']['policy_summary']['retention_plan_id']}\n\n"
        )
        parts.append(
            f"**Summary:** {access_retention_and_wipeout_info['retention']['policy_summary']['summary']}\n\n"
        )

        parts.append("#### Process Guide\n")
        parts.append("<!-- scope: periscope -->\n")
        if access_retention_and_wipeout_info['retention']['process_guide']["text"] == "":
            parts.append("N/A\n\n")
        else:
            parts.append(
                f"{access_retention_and_wipeout_info['retention']['process_guide']['text']}\n\n"
            )
        if access_retention_and_wipeout_info['retention']['process_guide']["notes"] != "":
            parts.append(
                f"**Additional Notes:** {access_retention_and_wipeout_info['retention']['process_guide']['notes']}\n\n"
            )

        parts.append("#### Exception(s) and Exemption(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(access_retention_and_wipeout_info['retention']['exceptions_and_exemptions']['exemptions']) == 0:
            parts.append("N/A\n\n")
        else:
            for exemption in access_retention_and_wipeout_info['retention']['exceptions_and_exemptions']['exemptions']:
                parts.append(f"**Exemption Code:** {exemption["exemption_code"]}\n")
                parts.append(f"**Summary:** {exemption['summary']}\n\n")
            parts.append("\n\n")
        if access_retention_and_wipeout_info['retention']['exceptions_and_exemptions']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {access_retention_and_wipeout_info['retention']['exceptions_and_exemptions']['notes']}\n\n"
            )

        parts.append("### Wipeout and Deletion\n\n")
        parts.append("#### Duration\n")
        parts.append("<!-- scope: periscope -->\n")
        parts.append(f"{access_retention_and_wipeout_info['wipeout_and_deletion']['duration']}\n\n")

        parts.append("#### Deletion Event Summary\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(access_retention_and_wipeout_info['wipeout_and_deletion']['deletion_event_summary']['sequence_of_events']) == 0:
            parts.append("N/A\n\n")
        else:
            parts.append("**Sequence of deletion and processing events:**\n")
            for event in access_retention_and_wipeout_info['wipeout_and_deletion']['deletion_event_summary']['sequence_of_events']:
                parts.append(f"- {event}\n")
            parts.append("\n\n")
        if access_retention_and_wipeout_info['wipeout_and_deletion']['deletion_event_summary']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {access_retention_and_wipeout_info['wipeout_and_deletion']['deletion_event_summary']['notes']}\n\n"
            )

        parts.append("#### Acceptable Means of Deletion\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(access_retention_and_wipeout_info['wipeout_and_deletion']['acceptable_means_of_deletion']) == 0:
            parts.append("N/A\n\n")
        else:
            for means in access_retention_and_wipeout_info['wipeout_and_deletion']['acceptable_means_of_deletion']:
                parts.append(f"- {means}\n")
            parts.append("\n\n")

        parts.append("#### Post-Deletion Obligations\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(access_retention_and_wipeout_info['wipeout_and_deletion']['post_deletion_obligations']['sequence_of_obligations']) == 0:
            parts.append("N/A\n\n")
        else:
            parts.append("**Sequence of post-deletion obligations:**\n")
            for obligation in access_retention_and_wipeout_info['wipeout_and_deletion']['post_deletion_obligations']['sequence_of_obligations']:
                parts.append(f"- {obligation}\n")
            parts.append("\n\n")
        if access_retention_and_wipeout_info['wipeout_and_deletion']['post_deletion_obligations']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {access_retention_and_wipeout_info['wipeout_and_deletion']['post_deletion_obligations']['notes']}\n\n"
            )

        parts.append("#### Operational Requirement(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(access_retention_and_wipeout_info['wipeout_and_deletion']['operational_requirements']) == 0:
            parts.append("N/A\n\n")
        else:
            parts.append("**Wipeout Integration Operational Requirements:**\n")
            for requirement in access_retention_and_wipeout_info['wipeout_and_deletion']['operational_requirements']:
                parts.append(f"- {requirement}\n")
            parts.append("\n\n")

        parts.append("#### Exceptions and Exemptions\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(access_retention_and_wipeout_info['wipeout_and_deletion']['exceptions_and_exemptions']['exemptions']) == 0:
            parts.append("N/A\n\n")
        else:
            for exemption in access_retention_and_wipeout_info['wipeout_and_deletion']['exceptions_and_exemptions']['exemptions']:
                parts.append(f"**Policy Exception Bug:** {exemption['policy_exception_bug']}\n")
                parts.append(f"**Summary:** {exemption['summary']}\n\n")
            parts.append("\n\n")
        if access_retention_and_wipeout_info['wipeout_and_deletion']['exceptions_and_exemptions']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {access_retention_and_wipeout_info['wipeout_and_deletion']['exceptions_and_exemptions']['notes']}\n\n"
            )

        self.markdown["access_retention_wipeout"] = "".join(parts)

    def update_provenance(
            self,
            provenance_info: dict
        ) -> None:
        if not provenance_info["display"]:
            self.markdown["provenance"] = ""
            return

        parts = []
        parts.append("## Provenance\n\n")

        parts.append("### Collection\n")

        parts.append("#### Method(s) Used\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(provenance_info["collection"]["methods_used"]) == 0:
            parts.append("N/A\n\n")
        else:
            for method in provenance_info["collection"]["methods_used"]:
                parts.append(f"- {method}\n")
            parts.append("\n\n")

        parts.append("#### Methodology Detail(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(provenance_info["collection"]["methodologies"]) == 0:
            parts.append("N/A\n\n")
        else:
            for detail in provenance_info["collection"]["methodologies"]:
                parts.append(f"**{detail['collection_type']}**\n\n")
                parts.append(f"**Source:** {detail['source']}\n\n")
                parts.append(f"**Platform:** {detail['platform']}\n\n")
                parts.append(
                    f"**Is this source considered sensitive or high-risk?** {detail['is_sensitive']}\n\n"
                )
                parts.append(f"**Dates of Collection:** {detail['dates_of_collection']}\n\n")
                parts.append(
                    f"**Primary modality of collection data:** {detail['primary_modality']}\n\n"
                )
                if detail['primary_modality'] in ("Multimodal (please specify)", "Others (please specify)"):
                    parts.append(
                        f"**Additional Modality Information:** {detail['primary_modality_other']}\n\n"
                    )
                parts.append(
                    f"**Update Frequency for collected data:** {detail['update_frequency']}\n\n"
                )
                if detail['update_frequency'] == "Others (please specify)":
                    parts.append(
                        f"**Additional Update Frequency Information:** {detail['update_frequency_other']}\n\n"
                    )
                parts.append("**Additional Links for this collection:**\n")
                if detail['links'] == []:
                    parts.append("N/A\n\n")
                if detail['links']['access_policy'] != "":
                    parts.append(f"- **Access Policy:** {detail['links']['access_policy']}\n")
                if detail['links']['wipeout_policy'] != "":
                    parts.append(f"- **Wipeout Policy:** {detail['links']['wipeout_policy']}\n")
                if detail['links']['retention_policy'] != "":
                    parts.append(f"- **Retention Policy:** {detail['links']['retention_policy']}\n")
                if detail['notes'] != "":
                    parts.append(f"**Additional Notes:** {detail['notes']}\n\n")
            parts.append("\n\n")

        parts.append("#### Source Description(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(provenance_info["collection"]["source_descriptions"]) == 0:
            parts.append("N/A\n\n")
        else:
            for description in provenance_info["collection"]["source_descriptions"]:
                parts.append(f"- **{description["name"]}** {description['source']}\n")
                if description["notes"] != "":
                    parts.append(f"**Additional Notes:** {description['notes']}\n\n")
            parts.append("\n\n")

        parts.append("#### Collection Cadence\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(provenance_info["collection"]["cadence"]) == 0:
            parts.append("N/A\n\n")
        else:
            for cadence in provenance_info["collection"]["cadence"]:
                parts.append(f"- {cadence}\n")
            parts.append("\n\n")

        parts.append("#### Data Integration\n")
        parts.append("<!-- scope: periscope -->\n\n")
        if len(provenance_info["collection"]["data_integrations"]) == 0:
            parts.append("N/A\n\n")
        else:
            for integration in provenance_info["collection"]["data_integrations"]:
                parts.append(f"**Source - {integration['source']}**\n\n")
                parts.append("**Included Fields**\n\n")
                parts.append("Data fields that were collected and are included in the dataset.\n\n")
                parts.append("Field Name | Description\n--- | ---\n")
                for field in integration["included_fields"]:
                    parts.append(f"{field['name']} | {field['description']}\n")
                parts.append("\n\n")
                if integration['included_notes'] != "":
                    parts.append(f"**Additional Notes:** {integration['included_notes']}\n\n")
                parts.append("\n\n")
                parts.append("**Excluded Fields**\n")
                parts.append("Data fields that were collected but are excluded from the dataset.\n")
                parts.append("Field Name | Description\n--- | ---\n")
                for field in integration["excluded_fields"]:
                    parts.append(f"{field['name']} | {field['description']}\n")
                parts.append("\n\n")
                if integration['excluded_notes'] != "":
                    parts.append(f"**Additional Notes:** {integration['excluded_notes']}\n\n")
                parts.append("\n\n")
            parts.append("\n\n")

        parts.append("#### Data Processing\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(provenance_info["collection"]["data_processings"]) == 0:
            parts.append("N/A\n\n")
        else:
            for processing in provenance_info["collection"]["data_processings"]:
                parts.append(
                    f"**Collection Method or Source - {processing['collection_method_or_source']}**\n\n"
                )
                parts.append(f"**Description:** {processing['description']}\n\n")
                parts.append(f"**Methods employed:** {processing['methods']}\n\n")
                parts.append(f"**Tools or libraries:** {processing['tools']}\n\n")
                if processing['notes'] != "":
                    parts.append(f"**Additional Notes:** {processing['notes']}\n\n")

        parts.append("### Collection Criteria\n")
        parts.append("#### Data Selection\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(provenance_info["collection_criteria"]["data_selection"]) == 0:
            parts.append("N/A\n\n")
        else:
            for criteria in provenance_info["collection_criteria"]["data_selection"]:
                parts.append(f"- **{criteria['method_or_source']}** {criteria['summary']}\n")
            parts.append("\n\n")
        if provenance_info["collection_criteria"]["data_selection_notes"] != "":
            parts.append(
                f"**Additional Notes:** {provenance_info['collection_criteria']['data_selection_notes']}\n\n"
            )

        parts.append("#### Data Inclusion\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(provenance_info["collection_criteria"]["data_inclusion"]) == 0:
            parts.append("N/A\n\n")
        else:
            for criteria in provenance_info["collection_criteria"]["data_inclusion"]:
                parts.append(f"- **{criteria['method_or_source']}** {criteria['summary']}\n")
            parts.append("\n\n")
        if provenance_info["collection_criteria"]["data_inclusion_notes"] != "":
            parts.append(
                f"**Additional Notes:** {provenance_info['collection_criteria']['data_inclusion_notes']}\n\n"
            )

        parts.append("#### Data Exclusion\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(provenance_info["collection_criteria"]["data_exclusion"]) == 0:
            parts.append("N/A\n\n")
        else:
            for criteria in provenance_info["collection_criteria"]["data_exclusion"]:
                parts.append(f"- **{criteria['method_or_source']}** {criteria['summary']}\n")
            parts.append("\n\n")
        if provenance_info["collection_criteria"]["data_exclusion_notes"] != "":
            parts.append(
                f"**Additional Notes:** {provenance_info['collection_criteria']['data_exclusion_notes']}\n\n"
            )

        parts.append("### Relationship to Source\n")
        parts.append("#### Use & Utility(ies)\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(provenance_info["relationship_to_source"]["use_utilities"]) == 0:
            parts.append("N/A\n\n")
        else:
            for relationship in provenance_info["relationship_to_source"]["use_utilities"]:
                parts.append(f"- **{relationship['source_type']}** {relationship['summary']}\n")
            parts.append("\n\n")
        if provenance_info["relationship_to_source"]["use_notes"] != "":
            parts.append(
                f"**Additional Notes:** {provenance_info['relationship_to_source']['use_notes']}\n\n"
            )

        parts.append("#### Benefit and Value(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(provenance_info["relationship_to_source"]["benefits"]) == 0:
            parts.append("N/A\n\n")
        else:
            for relationship in provenance_info["relationship_to_source"]["benefits"]:
                parts.append(f"- **{relationship['source_type']}** {relationship['summary']}\n")
            parts.append("\n\n")
        if provenance_info["relationship_to_source"]["benefits_notes"] != "":
            parts.append(
                f"**Additional Notes:** {provenance_info['relationship_to_source']['benefits_notes']}\n\n"
            )

        parts.append("#### Limitation(s) and Trade-Off(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(provenance_info["relationship_to_source"]["limitations"]) == 0:
            parts.append("N/A\n\n")
        else:
            for relationship in provenance_info["relationship_to_source"]["limitations"]:
                parts.append(f"- **{relationship['source_type']}** {relationship['summary']}\n")
            parts.append("\n\n")

        parts.append("### Version and Maintenance\n")
        parts.append("#### First Version\n")
        parts.append("<!-- scope: periscope -->\n")
        first_version = provenance_info['version_maintenance']['first_version']
        parts.append(f"- **Release date:** {first_version['release_date']}\n\n")
        parts.append(f"- **Link to dataset:** {first_version['link']}\n\n")
        parts.append(f"- **Status:** {first_version['status']}\n\n")
        parts.append(f"- **Size of Dataset:** {first_version['size']}\n\n")
        parts.append(f"- **Number of Instances:** {first_version['num_instances']}\n\n")

        parts.append("#### Note(s) and Caveat(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        parts.append(f"{provenance_info['version_maintenance']['notes_and_caveats']['text']}\n\n")
        if provenance_info['version_maintenance']['notes_and_caveats']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {provenance_info['version_maintenance']['notes_and_caveats']['notes']}\n\n"
            )

        parts.append("#### Cadence\n")
        parts.append("<!-- scope: telescope -->\n")
        parts.append(f"{provenance_info['version_maintenance']['cadence']}\n\n")
        if provenance_info['version_maintenance']['cadence_other'] != "":
            parts.append(
                f"**Additional Cadence Information:** {provenance_info['version_maintenance']['cadence_other']}\n\n"
            )

        parts.append("#### Last and Next Update(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        version_maintenance = provenance_info['version_maintenance']
        parts.append(f"- **Date of last update:** {version_maintenance['last_update']}\n\n")
        parts.append(f"- **Total data points affected:** {version_maintenance['total_affected']}\n\n")
        parts.append(f"- **Data points updated:** {version_maintenance['points_updated']}\n\n")
        parts.append(f"- **Data points added:** {version_maintenance['points_added']}\n\n")
        parts.append(f"- **Data points removed:** {version_maintenance['points_removed']}\n\n")
        parts.append(f"- **Date of next update:** {version_maintenance['next_update']}\n\n")

        parts.append("#### Changes on Update(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(provenance_info["version_maintenance"]["changes_on_update"]) == 0:
            parts.append("N/A\n\n")
        else:
            for change in provenance_info["version_maintenance"]["changes_on_update"]:
                parts.append(f"- **{change['source_type']}** {change['summary']}\n")
            parts.append("\n\n")
        if provenance_info["version_maintenance"]["changes_notes"] != "":
            parts.append(f"**Additional Notes:** {provenance_info['version_maintenance']['changes_notes']}\n\n")

        self.markdown["provenance"] = "".join(parts)

    def update_human_and_other_sensitive_attributes(
            self,
            human_and_other_sensitive_attributes_info: dict
        ) -> None:
        if not human_and_other_sensitive_attributes_info["display"]:
            self.markdown["human_and_other_sensitive_attributes"] = ""
            return

        parts = []
        parts.append("## Human and Other Sensitive Attributes\n\n")

        parts.append("#### Sensitive Human Attribute(s)\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(human_and_other_sensitive_attributes_info["sensitive_human_attributes"]) == 0:
            parts.append("N/A\n\n")
        else:
            for attribute in human_and_other_sensitive_attributes_info["sensitive_human_attributes"]:
                parts.append(f"- {attribute}\n")
            parts.append("\n\n")

        parts.append("#### Intentionality\n")
        parts.append("<!-- scope: periscope -->\n")

        parts.append("**Intentionally Collected Attributes**\n")
        parts.append("Human attributes were labeled or collected as "
                     "a part of the dataset creation process.\n\n")
        if len(human_and_other_sensitive_attributes_info["intentionality"]["intentionally_collected"]) == 0:
            parts.append("N/A\n\n")
        else:
            parts.append("Field Name | Description\n--- | ---\n")
            for attribute in human_and_other_sensitive_attributes_info["intentionality"]["intentionally_collected"]:
                parts.append(f"{attribute['field_name']} | {attribute['description']}\n")
            parts.append("\n\n")
        if human_and_other_sensitive_attributes_info["intentionality"]["intentional_notes"] != "":
            parts.append(
                f"**Additional Notes:** {human_and_other_sensitive_attributes_info['intentionality']['intentional_notes']}\n\n"
            )

        parts.append("**Unintentionally Collected Attributes**\n")
        parts.append("Human attributes were not explicitly collected "
                     "as a part of the dataset creation process but can "
                     "be inferred using additional methods.\n\n")
        if len(human_and_other_sensitive_attributes_info["intentionality"]["unintentionally_collected"]) == 0:
            parts.append("N/A\n\n")
        else:
            parts.append("Field Name | Description\n--- | ---\n")
            for attribute in human_and_other_sensitive_attributes_info["intentionality"]["unintentionally_collected"]:
                parts.append(f"{attribute['field_name']} | {attribute['description']}\n")
            parts.append("\n\n")
        if human_and_other_sensitive_attributes_info["intentionality"]["unintentional_notes"] != "":
            parts.append(
                f"**Additional Notes:** {human_and_other_sensitive_attributes_info['intentionality']['unintentional_notes']}\n\n"
            )

        parts.append("#### Rationale\n")
        parts.append("<!-- scope: microscope -->\n")
        parts.append(f"{human_and_other_sensitive_attributes_info['rationale']}\n\n")

        parts.append("#### Source(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(human_and_other_sensitive_attributes_info["sources"]["list"]) == 0:
            parts.append("N/A\n\n")
        else:
            for source in human_and_other_sensitive_attributes_info["sources"]["list"]:
                parts.append(f"- **{source['attribute']}** {source['source']}\n")
            parts.append("\n\n")
        if human_and_other_sensitive_attributes_info["sources"]["notes"] != "":
            parts.append(
                f"**Additional Notes:** {human_and_other_sensitive_attributes_info["sources"]["notes"]}\n\n"
            )

        parts.append("#### Methodology Detail(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(human_and_other_sensitive_attributes_info["methodology_details"]) == 0:
            parts.append("N/A\n\n")
        else:
            for detail in human_and_other_sensitive_attributes_info["methodology_details"]:
                parts.append(f"**Attribute - {detail['human_attribute']}**\n\n")
                parts.append(f"**Human Attribute Method:** {detail['collection_method']}\n\n")
                parts.append(f"**Collection task:** {detail['collection_task']}\n\n")
                parts.append("**Platforms, tools, or libraries:**\n")
                if len(detail['platforms_tools_or_libraries']) == 0:
                    parts.append("N/A\n\n")
                else:
                    for item in detail['platforms_tools_or_libraries']:
                        parts.append(f"- {item['name']}: {item['description']}\n")
                    parts.append("\n\n")
                if detail['notes'] != "":
                    parts.append(f"**Additional Notes:** {detail['notes']}\n\n")
            parts.append("\n\n")

        parts.append("#### Distribution(s)\n")
        parts.append("<!-- width: full -->\n")
        if len(human_and_other_sensitive_attributes_info["distributions"]) == 0:
            parts.append("N/A\n\n")
        else:
            for distribution in human_and_other_sensitive_attributes_info["distributions"]:
                parts.append(
                    f"{distribution['human_attribute']} | " + "| ".join(distribution['labels']) + "\n" + "--- | " * len(distribution['labels']) + "---\n"
                )
                for statistic in distribution['statistics']:
                    parts.append(f"{statistic['name']} | " + " | ".join(statistic['values']) + "\n")
                parts.append("\n\n")
                if distribution['caption'] != "":
                    parts.append(f"**Above:** {distribution['caption']}\n\n")
                if distribution['notes'] != "":
                    parts.append(f"**Additional Notes:** {distribution['notes']}\n\n")

        parts.append("#### Known Correlations\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(human_and_other_sensitive_attributes_info["known_correlations"]) == 0:
            parts.append("N/A\n\n")
        else:
            for correlation in human_and_other_sensitive_attributes_info["known_correlations"]:
                parts.append(f"[`{correlation['fields'][0]}`, `{correlation['fields'][1]}`]\n\n")
                parts.append(f"**Description:** {correlation['description']}\n\n")
                parts.append(
                    f"**Impact on dataset use:** {correlation['impact_on_dataset_use']}\n\n"
                )
                if correlation['notes'] != "":
                    parts.append(f"**Additional Notes:** {correlation['notes']}\n\n")

        parts.append("#### Risk(s) and Mitigation(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(human_and_other_sensitive_attributes_info["risks_and_mitigations"]) == 0:
            parts.append("N/A\n\n")
        else:
            for item in human_and_other_sensitive_attributes_info["risks_and_mitigations"]:
                parts.append(f"**{item['human_attribute']}**\n\n")
                parts.append(f"{item['summary']}\n\n")
                for risk in item['risk_entries']:
                    parts.append(f"**{risk['type']}:** {risk['description_mitigations']}\n\n")
                parts.append(
                    f"**Trade-offs, caveats, & other considerations:** {item['tradeoffs_caveats_and_considerations']}\n\n"
                )
                if item['notes'] != "":
                    parts.append(f"**Additional Notes:** {item['notes']}\n\n")

        self.markdown["human_and_other_sensitive_attributes"] = "".join(parts)

    def update_extended_use(
            self,
            extended_use_info: dict
        ) -> None:
        if not extended_use_info["display"]:
            self.markdown["extended_use"] = ""
            return

        parts = []
        parts.append("## Extended Use\n\n")

        parts.append("### Use with Other Data\n")

        parts.append("#### Safety Level\n")
        parts.append("<!-- scope: telescope -->\n")
        parts.append(f"{extended_use_info['use_with_other_data']['safety_level']}\n\n")

        parts.append("#### Known Safe Dataset(s) or Data Type(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(extended_use_info['use_with_other_data']['known_safe_datasets_or_types']) == 0:
            parts.append("N/A\n\n")
        else:
            for item in extended_use_info['use_with_other_data']['known_safe_datasets_or_types']:
                parts.append(f"**{item['dataset_or_type']}:** {item['summary']}\n")
            parts.append("\n\n")

        parts.append("#### Best Practices\n")
        parts.append("<!-- scope: microscope -->\n")
        parts.append(f"{extended_use_info['use_with_other_data']['best_practices']['text']}\n")
        if extended_use_info['use_with_other_data']['best_practices']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {extended_use_info['use_with_other_data']['best_practices']['notes']}\n\n"
            )

        if extended_use_info['use_with_other_data']['safety_level'] in (
            "Conditionally safe to use with other data",
            "Should not be used with other data"
        ):
            parts.append("#### Known Unsafe Dataset(s) or Data Type(s)\n")
            parts.append("<!-- scope: periscope -->\n")
            if len(extended_use_info['use_with_other_data']['known_unsafe_datasets_or_types']) == 0:
                parts.append("N/A\n\n")
            else:
                for item in extended_use_info['use_with_other_data']['known_unsafe_datasets_or_types']:
                    parts.append(f"**{item['dataset_or_type']}:** {item['summary']}\n")
                parts.append("\n\n")

            parts.append("#### Limitation(s) and Recommendation(s)\n")
            parts.append("<!-- scope: microscope -->\n")
            parts.append(
                f"{extended_use_info['use_with_other_data']['limitations_and_recommendations']['summary']}\n"
            )
            for item in extended_use_info['use_with_other_data']['limitations_and_recommendations']['list']:
                parts.append(f"**{item['limitation']}**: {item['summary_recommendation']}\n\n")
            if extended_use_info['use_with_other_data']['limitations_and_recommendations']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {extended_use_info['use_with_other_data']['limitations_and_recommendations']['notes']}\n\n"
                )

        parts.append("### Forking & Sampling\n")

        parts.append("#### Safety Level\n")
        parts.append("<!-- scope: telescope -->\n")
        parts.append(f"{extended_use_info['forking_and_sampling']['safety_level']}\n\n")

        parts.append("#### Acceptable Sampling Method(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(extended_use_info['forking_and_sampling']['acceptable_sampling_methods']) == 0:
            parts.append("N/A\n\n")
        else:
            for method in extended_use_info['forking_and_sampling']['acceptable_sampling_methods']:
                parts.append(f"- {method}\n")
            parts.append("\n\n")

        parts.append("#### Best Practice(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        parts.append(f"{extended_use_info['forking_and_sampling']['best_practices']['text']}\n")
        if extended_use_info['forking_and_sampling']['best_practices']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {extended_use_info['forking_and_sampling']['best_practices']['notes']}\n\n"
            )

        if extended_use_info['forking_and_sampling']['safety_level'] in (
            "Conditionally safe to fork and/or sample",
            "Should not be forked and/or sampled"
        ):
            parts.append("#### Risk(s) and Mitigation(s)\n")
            parts.append("<!-- scope: periscope -->\n")
            parts.append(
                f"{extended_use_info['forking_and_sampling']['risks_and_mitigations']['summary']}\n"
            )
            for item in extended_use_info['forking_and_sampling']['risks_and_mitigations']['list']:
                parts.append(f"**{item['risk']}**: {item['summary_mitigation']}\n\n")
            if extended_use_info['forking_and_sampling']['risks_and_mitigations']['notes'] != "":
                parts.append(
                    f"**Additional Notes:** {extended_use_info['forking_and_sampling']['risks_and_mitigations']['notes']}\n\n"
                )

            parts.append("#### Limitation(s) and Recommendation(s)\n")
            parts.append("<!-- scope: microscope -->\n")
            parts.append(
                f"{extended_use_info['forking_and_sampling']['limitations_and_recommendations']['summary']}\n"
            )
            for item in extended_use_info['forking_and_sampling']['limitations_and_recommendations']['list']:
                parts.append(f"**{item['limitation']}**: {item['summary_recommendation']}\n\n")

        parts.append("### Use in ML or AI Systems\n")

        parts.append("#### Dataset Use(s)\n")
        parts.append("<!-- scope: telescope -->\n")
        for use_case in extended_use_info['use_in_ml_or_ai_systems']['dataset_use_cases']:
            parts.append(f"- {use_case}\n")
        parts.append("\n\n")

        parts.append("#### Notable Feature(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        parts.append(
            f"**Exploration Demo:** {extended_use_info['use_in_ml_or_ai_systems']['notable_feature_sets']['exploration_demo']}\n\n"
        )
        for field in extended_use_info['use_in_ml_or_ai_systems']['notable_feature_sets']['notable_fields']:
            parts.append(f"- **{field['name']}**: {field['description']}\n")
        parts.append("\n\n")
        if extended_use_info['use_in_ml_or_ai_systems']['notable_feature_sets']['caption'] != "":
            parts.append(
                f"**Above:** {extended_use_info['use_in_ml_or_ai_systems']['notable_feature_sets']['caption']}\n\n"
            )
        if extended_use_info['use_in_ml_or_ai_systems']['notable_feature_sets']['notes'] != "":
            parts.append(
                f"**Additional Notes:** {extended_use_info['use_in_ml_or_ai_systems']['notable_feature_sets']['notes']}\n\n"
            )

        parts.append("#### Usage Guideline(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        usage_guidelines = extended_use_info['use_in_ml_or_ai_systems']['usage_guidelines']
        parts.append(f"**Usage Guidelines:** {usage_guidelines['guidelines']}\n\n")
        parts.append(f"**Approval Steps:** {usage_guidelines['approval_steps']}\n\n")
        parts.append(f"**Reviewer:** {usage_guidelines['reviewer']}\n\n")
        if usage_guidelines['notes'] != "":
            parts.append(f"**Additional Notes:** {usage_guidelines['notes']}\n\n")

        parts.append("#### Distribution(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        parts.append("Set | Number of data points\n--- | ---\n")
        distributions = extended_use_info['use_in_ml_or_ai_systems']['distributions']
        parts.append(f"Train | {distributions['table']['train']}\n")
        parts.append(f"Test | {distributions['table']['test']}\n")
        parts.append(f"Validation | {distributions['table']['validation']}\n")
        parts.append(f"Dev | {distributions['table']['dev']}\n\n")
        if distributions['caption'] != "":
            parts.append(f"**Above:** {distributions['caption']}\n\n")
        if distributions['notes'] != "":
            parts.append(f"**Additional Notes:** {distributions['notes']}\n\n")

        parts.append("#### Known Correlation(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(extended_use_info['use_in_ml_or_ai_systems']['known_correlations']) == 0:
            parts.append("N/A\n\n")
        else:
            for correlation in extended_use_info['use_in_ml_or_ai_systems']['known_correlations']:
                parts.append(f"[`{correlation['fields'][0]}`, `{correlation['fields'][1]}`]\n\n")
                parts.append(f"**Description:** {correlation['description']}\n\n")
                parts.append(
                    f"**Impact on dataset use:** {correlation['impact_on_dataset_use']}\n\n"
                )
                parts.append(
                    f"**Risks from correlation:** {correlation['risks_from_correlation']}\n\n"
                )
                if correlation['notes'] != "":
                    parts.append(f"**Additional Notes:** {correlation['notes']}\n\n")

        parts.append("#### Split Statistics\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(extended_use_info['use_in_ml_or_ai_systems']['split_statistics']['table']) == 0:
            parts.append("N/A\n\n")
        else:
            parts.append("Statistic | Train | Test | Valid | Dev\n--- | --- | --- | --- | ---\n")
            for stat in extended_use_info['use_in_ml_or_ai_systems']['split_statistics']['table']:
                parts.append(
                    f"{stat['statistic']} | {stat['train']} | {stat['test']} | {stat['validation']} | {stat['dev']}\n"
                )
            parts.append("\n\n")
        if extended_use_info['use_in_ml_or_ai_systems']['split_statistics']['caption'] != "":
            parts.append(
                f"**Above:** {extended_use_info['use_in_ml_or_ai_systems']['split_statistics']['caption']}\n\n"
            )

        self.markdown["extended_use"] = "".join(parts)

    def update_transformations(
            self,
            transformations_info: dict
        ) -> None:
        if not transformations_info["display"]:
            self.markdown["transformations"] = ""
            return
        parts = []
        parts.append("## Transformations\n\n")

        parts.append("### Synopsis\n")

        parts.append("#### Transformation(s) Applied\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(transformations_info["synopsis"]["types_applied"]) == 0:
            parts.append("N/A\n\n")
        else:
            for transformation in transformations_info["synopsis"]["types_applied"]:
                parts.append(f"- {transformation}\n")
            parts.append("\n\n")

        parts.append("#### Field(s) Transformed\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(transformations_info["synopsis"]["fields_transformed"]) == 0:
            parts.append("N/A\n\n")
        else:
            for fields in transformations_info["synopsis"]["fields_transformed"]:
                parts.append(f"**{fields['transformation_type']}**\n\n")
                parts.append("Field Name | Source & Target\n--- | ---\n")
                for field in fields["fields"]:
                    parts.append(f"{field['name']} | {field['source']}: {field['target']}\n")
                parts.append("\n\n")
                if fields['notes'] != "":
                    parts.append(f"**Additional Notes:** {fields['notes']}\n\n")

        parts.append("#### Library(ies) and Method(s) Used\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(transformations_info["synopsis"]["libraries_methods"]) == 0:
            parts.append("N/A\n\n")
        else:
            for item in transformations_info["synopsis"]["libraries_methods"]:
                parts.append(f"**{item['transformation_type']}**\n\n")
                parts.append(f"**Method** {item['method']}\n\n")
                parts.append("**Platforms, tools, or libraries:**\n")
                if len(item['platforms']) == 0:
                    parts.append("N/A\n\n")
                else:
                    for platform in item['platforms']:
                        parts.append(f"- {platform['name']}: {platform['description']}\n")
                    parts.append("\n\n")
                parts.append(f"**Transformation Results:** {item['results']}\n\n")
                if item['notes'] != "":
                    parts.append(f"**Additional Notes:** {item['notes']}\n\n")

        parts.append("### Breakdown of Transformations\n")
        for transformation, info in transformations_info["breakdown"].items():
            if transformation == 'cleaning_missing_values':
                transformation = "Cleaning Missing Value(s)"
            elif transformation == 'cleaning_mismatched_values':
                transformation = "Cleaning Mismatched Value(s)"
            elif transformation == 'anomalies':
                transformation = "Anomalies"
            elif transformation == 'dimensionality_reduction':
                transformation = "Dimensionality Reduction"
            elif transformation == 'joining_input_sources':
                transformation = "Joining Input Sources"
            elif transformation == 'redaction_anonymization':
                transformation = "Redaction or Anonymization"
            parts.append(f"#### {transformation}\n")
            parts.append("<!-- scope: telescope -->\n")
            parts.append(f"{info['summary']}\n\n")
            if len(info['fields']) == 0:
                parts.append("N/A\n\n")
            else:
                for field in info['fields']:
                    parts.append(f"**{field['name']}:** {field['count']}\n")

            parts.append("#### Method(s) Used\n")
            parts.append("<!-- scope: periscope -->\n")
            parts.append(f"{info['methods']['summary']}\n\n")
            parts.append("**Platforms, tools, or libraries:**\n")
            if len(info['methods']['platforms']) == 0:
                parts.append("N/A\n\n")
            else:
                for platform in info['methods']['platforms']:
                    parts.append(f"- {platform['name']}: {platform['description']}\n")
                parts.append("\n\n")

            parts.append("#### Comparative Summary\n")
            parts.append("<!-- scope: microscope -->\n")
            parts.append(f"{info['comparative']['summary']}\n\n")
            parts.append("**Field Name** | **Diff**\n--- | ---\n")
            for field in info['comparative']['table']:
                parts.append(f"{field['field']} | {field['before']}:{field['after']}\n")
            parts.append("\n\n")
            if info['comparative']['caption'] != "":
                parts.append(f"**Above:** {info['comparative']['caption']}\n\n")
            if info['comparative']['notes'] != "":
                parts.append(f"**Additional Notes:** {info['comparative']['notes']}\n\n")
            parts.append("\n\n")

            parts.append("#### Residual & Other Risk(s)\n")
            parts.append("<!-- scope: telescope -->\n")
            parts.append(f"{info['risks']['summary']}\n\n")
            if len(info['risks']['list']) == 0:
                parts.append("N/A\n\n")
            else:
                for risk in info['risks']['list']:
                    parts.append(f"**{risk['type']}**: {risk['description']}\n\n")

            parts.append("#### Human Oversight Measure(s)\n")
            parts.append("<!-- scope: periscope -->\n")
            parts.append(f"{info['human_oversight']}\n\n")

            parts.append("#### Additional Considerations\n")
            parts.append("<!-- scope: microscope -->\n")
            parts.append(f"{info['additional_considerations']}\n\n")

        self.markdown["transformations"] = "".join(parts)

    def update_annotations_and_labeling(
            self,
            annotations_and_labeling_info: dict
        ) -> None:
        if not annotations_and_labeling_info["display"]:
            self.markdown["annotations_labeling"] = ""
            return

        parts = []
        parts.append("## Annotations & Labeling\n\n")

        parts.append("#### Annotation Workforce Type\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(annotations_and_labeling_info["workforce_types"]) == 0:
            parts.append("N/A\n\n")
        else:
            for workforce_type in annotations_and_labeling_info["workforce_types"]:
                parts.append(f"- {workforce_type}\n")
            parts.append("\n\n")

        parts.append("#### Annotation Characteristic(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(annotations_and_labeling_info["characteristics"]) == 0:
            parts.append("N/A\n\n")
        else:
            for characteristic in annotations_and_labeling_info["characteristics"]:
                parts.append(f"**{characteristic['annotation_type']}** | **Number**\n--- | ---\n")
                for item in characteristic["table"]:
                    parts.append(f"{item['metric']} | {item['number']}\n")
                parts.append("\n\n")
                if characteristic['caption'] != "":
                    parts.append(f"**Above:** {characteristic['caption']}\n\n")
                if characteristic['notes'] != "":
                    parts.append(f"**Additional Notes:** {characteristic['notes']}\n\n")

        parts.append("#### Annotation Description(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(annotations_and_labeling_info["descriptions"]) == 0:
            parts.append("N/A\n\n")
        else:
            for description in annotations_and_labeling_info["descriptions"]:
                parts.append(f"**{description['annotation_type']}**\n\n")
                parts.append(f"**Description:** {description['description']}\n\n")
                parts.append(f"**Link:** {description['link']}\n\n")
                parts.append("**Platforms, tools, or libraries:**\n")
                if description['platforms'] == []:
                    parts.append("N/A\n\n")
                else:
                    for platform in description['platforms']:
                        parts.append(f"- {platform['name']}: {platform['description']}\n")
                if description['notes'] != "":
                    parts.append(f"**Additional Notes:** {description['notes']}\n\n")

        parts.append("#### Annotation Distribution(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(annotations_and_labeling_info["distributions"]) == 0:
            parts.append("N/A\n\n")
        else:
            for distribution in annotations_and_labeling_info["distributions"]:
                parts.append(f"**{distribution['annotation_type']}** | **Number**\n--- | ---\n")
                for item in distribution['items']:
                    parts.append(
                        f"{item['annotations']} | {item['number']} ({item['percentage']})\n"
                    )
                parts.append("\n\n")
                if distribution['caption'] != "":
                    parts.append(f"**Above:** {distribution['caption']}\n\n")
                if distribution['notes'] != "":
                    parts.append(f"**Additional Notes:** {distribution['notes']}\n\n")

        parts.append("#### Annotation Task(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(annotations_and_labeling_info["tasks"]) == 0:
            parts.append("N/A\n\n")
        else:
            for task in annotations_and_labeling_info["tasks"]:
                parts.append(f"**{task['task_type']}**\n\n")
                parts.append(f"**Task description:** {task['description']}\n\n")
                parts.append(f"**Task instructions:** {task['instructions']}\n\n")
                parts.append(f"**Methods used:** {task['methods']}\n\n")
                parts.append(
                    f"**Inter-rater adjudication policy:** {task['adjudication_policy']}\n\n"
                )
                parts.append(f"**Golden questions:** {task['golden_questions']}\n\n")
                if task['notes'] != "":
                    parts.append(f"**Additional Notes:** {task['notes']}\n\n")

        parts.append("### Human Annotators\n\n")
        parts.append("#### Annotator Description(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(annotations_and_labeling_info["human_annotators"]["descriptions"]) == 0:
            parts.append("N/A\n\n")
        else:
            for description in annotations_and_labeling_info["human_annotators"]["descriptions"]:
                parts.append(f"**{description['annotation_type']}**\n\n")
                parts.append(f"**Task type:** {description['task_type']}\n\n")
                parts.append(
                    f"**Number of unique annotators:** {description['num_annotators']}\n\n"
                )
                parts.append(f"**Expertise of annotators:** {description['expertise']}\n\n")
                parts.append(f"**Description of annotators:** {description['description']}\n\n")
                parts.append(
                    f"**Language distribution of annotators:** {description['language_distribution']}\n\n"
                )
                parts.append(
                    f"**Geographic distribution of annotators:** {description['geographic_distribution']}\n\n"
                )
                parts.append(
                    f"**Summary of annotation instructions:** {description['annotation_instructions']}\n\n"
                )
                parts.append(f"**Summary of gold questions:** {description['gold_questions']}\n\n")
                parts.append(f"**Annotation platforms:** {description['platforms']}\n\n")
                if description['notes'] != "":
                    parts.append(f"**Additional Notes:** {description['notes']}\n\n")

        parts.append("#### Annotator Task(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(annotations_and_labeling_info["human_annotators"]["tasks"]) == 0:
            parts.append("N/A\n\n")
        else:
            for task in annotations_and_labeling_info["human_annotators"]["tasks"]:
                parts.append(f"**{task['task_type']}**\n\n")
                parts.append(f"**Task description:** {task['description']}\n\n")
                parts.append(f"**Task instructions:** {task['instructions']}\n\n")
                parts.append(f"**Methods used:** {task['methods']}\n\n")
                parts.append(
                    f"**Inter-rater adjudication policy:** {task['adjudication_policy']}\n\n"
                )
                parts.append(f"**Golden questions:** {task['golden_questions']}\n\n")
                if task['notes'] != "":
                    parts.append(f"**Additional Notes:** {task['notes']}\n\n")

        for name in ["Language(s)", "Location(s)", "Gender(s)"]:
            parts.append(f"#### {name}\n")
            key = ""
            if name == "Language(s)":
                parts.append("<!-- scope: telescope -->\n")
                key = "languages"
            elif name == "Location(s)":
                parts.append("<!-- scope: periscope -->\n")
                key = "locations"
            elif name == "Gender(s)":
                parts.append("<!-- scope: microscope -->\n")
                key = "genders"
            if len(annotations_and_labeling_info["human_annotators"][key]) == 0:
                parts.append("N/A\n\n")
            else:
                for item in annotations_and_labeling_info["human_annotators"][key]:
                    parts.append(f"**{item['validation_type']}**\n\n")
                    for sub_item in item["items"]:
                        parts.append(f"- {sub_item['name']} [{sub_item['percentage']}]\n")
                    if item['caption'] != "":
                        parts.append(f"**Above:** {item['caption']}\n\n")
                    if item['notes'] != "":
                        parts.append(f"**Additional Notes:** {item['notes']}\n\n")

        self.markdown["annotations_labeling"] = "".join(parts)

    def update_validation_types(
            self,
            validation_types_info: dict
        ) -> None:
        if not validation_types_info["display"]:
            self.markdown["validation_types"] = ""
            return

        parts = []
        parts.append("## Validation Types\n\n")

        parts.append("#### Method(s)\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(validation_types_info["methods"]) == 0:
            parts.append("N/A\n\n")
        else:
            for method in validation_types_info["methods"]:
                parts.append(f"- {method}\n")
            parts.append("\n\n")

        parts.append("#### Breakdown(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(validation_types_info["breakdowns"]) == 0:
            parts.append("N/A\n\n")
        else:
            for breakdown in validation_types_info["breakdowns"]:
                parts.append(f"**{breakdown['validation_type']}**\n\n")
                parts.append(
                    f"**Number of Data Points Validated:** {breakdown['n_data_points_validated']}\n\n"
                )
                parts.append("**Fields Validated**\nField | Count (if available)\n--- | ---\n")
                for field in breakdown["fields_validated"]:
                    parts.append(
                        f"{field['field']} | {field['count'] if field['count'] != "" else 'N/A'}\n"
                    )
                parts.append("\n\n")
                if breakdown['caption'] != "":
                    parts.append(f"**Above:** {breakdown['caption']}\n\n")

        parts.append("#### Description(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(validation_types_info["description"]) == 0:
            parts.append("N/A\n\n")
        else:
            for description in validation_types_info["description"]:
                parts.append(f"**{description['validation_type']}**\n\n")
                parts.append(f"**Method:** {description['method']}\n\n")
                parts.append("**Platforms, tools, or libraries:**\n\n")
                if description['platforms'] == []:
                    parts.append("N/A\n\n")
                else:
                    for item in description['platforms']:
                        parts.append(f"- {item}\n")
                    parts.append("\n\n")
                parts.append(f"**Validation Results:** {description['validation_results']}\n\n")
                if description['notes'] != "":
                    parts.append(f"**Additional Notes:** {description['notes']}\n\n")
            parts.append("\n\n")

        parts.append("### Description of Human Validators\n\n")

        parts.append("#### Characteristic(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(validation_types_info["description_of_human_validators"]["characteristics"]) == 0:
            parts.append("N/A\n\n")
        else:
            for characteristic in validation_types_info["description_of_human_validators"]["characteristics"]:
                parts.append(f"**{characteristic['validation_type']}**\n\n")
                parts.append(f"- Unique validators: {characteristic['unique_validators']}\n")
                parts.append(
                    f"- Number of examples per validator: {characteristic['n_per_validator']}\n"
                )
                parts.append(f"- Average cost/task/validator: {characteristic['average_cost']}\n")
                parts.append(f"- Training provided: {characteristic['training_provided']}\n")
                parts.append(f"- Expertise required: {characteristic['expertise_required']}\n")
                parts.append("\n\n")

        parts.append("#### Description(s)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(validation_types_info["description_of_human_validators"]["descriptions"]) == 0:
            parts.append("N/A\n\n")
        else:
            for description in validation_types_info["description_of_human_validators"]["descriptions"]:
                parts.append(f"**{description['validation_type']}**\n\n")
                parts.append(
                    f"**Validator description:** {description['validator_description']}\n\n"
                )
                parts.append(f"**Training provided:** {description['training_provided']}\n\n")
                parts.append(
                    f"**Validator selection criteria:** {description['validator_selection_criteria']}\n\n"
                )
                if description['notes'] != "":
                    parts.append(f"**Additional Notes:** {description['notes']}\n\n")

        for name in ["Language(s)", "Location(s)", "Gender(s)"]:
            parts.append(f"#### {name}\n")
            key = ""
            if name == "Language(s)":
                parts.append("<!-- scope: telescope -->\n")
                key = "languages"
            elif name == "Location(s)":
                parts.append("<!-- scope: periscope -->\n")
                key = "locations"
            elif name == "Gender(s)":
                parts.append("<!-- scope: microscope -->\n")
                key = "genders"
            if len(validation_types_info["description_of_human_validators"][key]) == 0:
                parts.append("N/A\n\n")
            else:
                for item in validation_types_info["description_of_human_validators"][key]:
                    parts.append(f"**{item['validation_type']}**\n\n")
                    for sub_item in item["items"]:
                        parts.append(f"- {sub_item['name']} [{sub_item['percentage']}]\n")
                    if item['caption'] != "":
                        parts.append(f"**Above:** {item['caption']}\n\n")
                    if item['notes'] != "":
                        parts.append(f"**Additional Notes:** {item['notes']}\n\n")

        self.markdown["validation_types"] = "".join(parts)

    def update_sampling_methods(
            self,
            sampling_methods_info: dict
        ) -> None:
        if not sampling_methods_info["display"]:
            self.markdown["sampling_methods"] = ""
            return
        parts = []
        parts.append("## Sampling Methods\n\n")

        parts.append("#### Method(s) Used\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(sampling_methods_info["method_used"]) == 0:
            parts.append("N/A\n\n")
        else:
            for method in sampling_methods_info["method_used"]:
                parts.append(f"- {method}\n")
            parts.append("\n\n")

        parts.append("#### Characteristic(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(sampling_methods_info["characteristics"]) == 0:
            parts.append("N/A\n\n")
        else:
            for characteristic in sampling_methods_info["characteristics"]:
                parts.append(f"{characteristic['sampling_type']} | **Number**\n--- | ---\n")
                parts.append(f"Upstream Source | {characteristic['upstream_source']}\n")
                parts.append(f"Total data sampled | {characteristic['total_data_sampled']}\n")
                parts.append(f"Sample size | {characteristic['sample_size']}\n")
                parts.append(f"Threshold applied | {characteristic['threshold_applied']}\n")
                parts.append(f"Sampling rate | {characteristic['sampling_rate']}\n")
                parts.append(f"Sample mean | {characteristic['sample_mean']}\n")
                parts.append(f"Sample std. dev | {characteristic['sample_std']}\n")
                parts.append(f"Sampling distribution | {characteristic['sampling_distribution']}\n")
                parts.append(f"Sampling variation | {characteristic['sampling_variation']}\n")
                parts.append(f"Sample statistic | {characteristic['sample_statistic']}\n\n")
                if characteristic['caption'] != "":
                    parts.append(f"**Above:** {characteristic['caption']}\n\n")
                if characteristic['notes'] != "":
                    parts.append(f"**Additional Notes:** {characteristic['notes']}\n\n")
            parts.append("\n\n")

        parts.append("#### Sampling Criteria\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(sampling_methods_info["sampling_criteria"]) == 0:
            parts.append("N/A\n\n")
        else:
            for criteria in sampling_methods_info["sampling_criteria"]:
                parts.append(f"- **{criteria['sampling_method']}** {criteria['summary']}\n")
            parts.append("\n\n")

        self.markdown["sampling_methods"] = "".join(parts)

    def update_known_applications_and_benchmarks(
            self,
            known_applications_and_benchmarks_info: dict
        ) -> None:
        if not known_applications_and_benchmarks_info["display"]:
            self.markdown["known_applications_benchmarks"] = ""
            return

        parts = []
        parts.append("## Known Applications & Benchmarks\n\n")

        parts.append("#### ML Application(s)\n")
        parts.append("<!-- scope: telescope -->\n")
        if len(known_applications_and_benchmarks_info["ml_applications"]) == 0:
            parts.append("N/A\n\n")
        else:
            for i, application in enumerate(
                known_applications_and_benchmarks_info["ml_applications"]
            ):
                if i != len(known_applications_and_benchmarks_info["ml_applications"])-1:
                    parts.append(f"`{application}`, ")
                else:
                    parts.append(f"`{application}`\n\n")
            parts.append("\n\n")

        parts.append("#### Evaluation Result(s)\n")
        parts.append("<!-- scope: periscope -->\n")
        if len(known_applications_and_benchmarks_info["evaluation_results"]) == 0:
            parts.append("N/A\n\n")
        else:
            for result in known_applications_and_benchmarks_info["evaluation_results"]:
                parts.append(f"**{result['model_name']}**\n\n")
                parts.append(f"**Model Card:** {result['model_card_link']}\n\n")
                parts.append("Evaluation Results:\n")
                parts.append(f"{result['evaluation_results']}\n\n")
                if result['caption'] != "":
                    parts.append(f"**Above:** {result['caption']}\n\n")
                if result['notes'] != "":
                    parts.append(f"**Additional Notes:** {result['notes']}\n\n")
            parts.append("\n\n")

        parts.append("#### Evaluation Process(es)\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(known_applications_and_benchmarks_info["evaluation_processes"]) == 0:
            parts.append("N/A\n\n")
        else:
            for result in known_applications_and_benchmarks_info["evaluation_processes"]:
                parts.append(f"**{result['model_name']}**\n\n")
                parts.append(f"{result['method_used']}\n")
                parts.append(f"- **Process:** {result['process']}\n")
                parts.append(f"- **Factors:** {result['factors']}\n")
                parts.append(f"- **Considerations:** {result['considerations']}\n")
                parts.append(f"- **Results:** {result['results']}\n\n")
                if result['notes'] != "":
                    parts.append(f"**Additional Notes:** {result['notes']}\n\n")
            parts.append("\n\n")

        parts.append("#### Description(s) and Statistic(s)\n")
        parts.append("<!-- scope: periscope -->\n\n")
        if len(known_applications_and_benchmarks_info["descriptions_and_statistics"]) == 0:
            parts.append("N/A\n\n")
        else:
            for description in known_applications_and_benchmarks_info["descriptions_and_statistics"]:
                parts.append(f"**{description['model_name']}**\n\n")
                parts.append(f"**Model Card:** {description['model_card_link']}\n\n")
                parts.append(f"**Model Description:** {description['model_description']}\n\n")
                if description['notes'] != "":
                    parts.append(f"**Additional Notes:** {description['notes']}\n\n")
            parts.append("\n\n")

        parts.append("#### Expected Performance and Known Caveats\n")
        parts.append("<!-- scope: microscope -->\n")
        if len(known_applications_and_benchmarks_info["expected_performance_and_caveats"]) == 0:
            parts.append("N/A\n\n")
        else:
            for performance in known_applications_and_benchmarks_info["expected_performance_and_caveats"]:
                parts.append(f"**{performance['model_name']}**\n\n")
                parts.append(
                    f"**Expected Performance:** {performance['excepected_performance']}\n\n"
                )
                parts.append(f"**Known Caveats:** {performance['known_caveats']}\n\n")
                if performance['notes'] != "":
                    parts.append(f"**Additional Notes:** {performance['notes']}\n\n")
            parts.append("\n\n")

        self.markdown["known_applications_benchmarks"] = "".join(parts)

    def update_terms_of_art(
            self,
            terms_of_art_info: list
        ) -> None:
        if terms_of_art_info == []:
            return
        parts = []
        parts.append("## Terms of Art\n\n")
        parts.append("### Concepts and Definitions referenced in this Data Card\n\n")

        for term_dict in terms_of_art_info:
            parts.append(f"#### {term_dict["term"]}\n\n")
            if "definition" in term_dict:
                parts.append(f"Definition: {term_dict['definition']}\n\n")
            if "source" in term_dict:
                parts.append(f"Source: {term_dict['source']}\n\n")
            if "interpretation" in term_dict:
                parts.append(f"Interpretation: {term_dict['interpretation']}\n\n")

        self.markdown["terms_of_art"] = "".join(parts)

    def update_reflections_on_data(
            self,
            reflections_on_data_info: dict
        ) -> None:
        if reflections_on_data_info == []:
            return
        parts = []
        parts.append("## Reflections on Data\n\n")

        for reflection in reflections_on_data_info:
            if reflection["title"] != "" and reflection["notes"] != "":
                parts.append(f"### {reflection["title"]}\n")
                parts.append(f"{reflection["notes"]}\n\n")

        self.markdown["reflections_on_data"] = "".join(parts)

    ############################
    #       JSON to MD         #
    ############################

    def save_json(
            self,
            card_json: dict
        ) -> None:
        """
        Saves the provided JSON representation of the data card to a file in the specified save path.

        Args:
            card_json (dict): The JSON representation of the data card.
        """
        output_json = Path(self.save_path) / f"{self.dataset_name}.json"
        with output_json.open("w", encoding="utf-8") as f:
            json.dump(card_json, f, indent=4)

    def json_to_md(
            self,
            card_json: dict
        ) -> None:
        """
        Converts the provided JSON representation of the data card into markdown format and 
        updates the DataCard instance.

        Args:
            card_json (dict): The JSON representation of the data card.
        """
        self.save_json(card_json)

        card_json = self._sanitize_card_json(card_json)

        if "summary" in card_json:
            self.update_summary(
                card_json["summary"]
            )
        if "authorship" in card_json:
            self.update_authorship(
                card_json["authorship"]
            )
        if "dataset_overview" in card_json:
            self.update_dataset_overview(
                card_json["dataset_overview"]
            )
        if "example_of_data_points" in card_json:
            self.update_example_data_points(
                card_json["example_of_data_points"]
            )
        if "motivations_intentions" in card_json:
            self.update_motivations_and_intentions(
                card_json["motivations_intentions"]
            )
        if "access_retention_wipeout" in card_json:
            self.update_access_retention_and_wipeout(
                card_json["access_retention_wipeout"]
            )
        if "provenance" in card_json:
            self.update_provenance(
                card_json["provenance"]
            )
        if "human_and_other_sensitive_attributes" in card_json:
            self.update_human_and_other_sensitive_attributes(
                card_json["human_and_other_sensitive_attributes"]
            )
        if "extended_use" in card_json:
            self.update_extended_use(
                card_json["extended_use"]
            )
        if "transformations" in card_json:
            self.update_transformations(
                card_json["transformations"]
            )
        if "annotations_labeling" in card_json:
            self.update_annotations_and_labeling(
                card_json["annotations_labeling"]
            )
        if "validation_types" in card_json:
            self.update_validation_types(
                card_json["validation_types"]
            )
        if "sampling_methods" in card_json:
            self.update_sampling_methods(
                card_json["sampling_methods"]
            )
        if "known_applications_benchmarks" in card_json:
            self.update_known_applications_and_benchmarks(
                card_json["known_applications_benchmarks"]
            )
        if "terms_of_art" in card_json:
            self.update_terms_of_art(
                card_json["terms_of_art"]
            )
        if "reflections_on_data" in card_json:
            self.update_reflections_on_data(
                card_json["reflections_on_data"]
            )

    ############################
    #       GETTERS            #
    ############################

    def get_markdown(self) -> dict:
        """
        Returns the markdown representation of the data card.

        Returns:
            dict: The markdown representation of the data card.
        """
        return self.rendered

    def get_json_path(self) -> str:
        """
        Returns the path to the JSON file of the data card.

        Returns:
            str: The path to the JSON file of the data card.
        """
        return str(Path(self.save_path) / f"{self.dataset_name}.json")

    ############################
    #       Finalising         #
    ############################

    @typechecked
    def render(
        self
    ) -> None:
        """
        Renders the data card by concatenating all the markdown sections and writing it to a file.
        """
        self.rendered = ""
        for _, value in self.markdown.items():
            if value != "":
                self.rendered += value + "\n\n"

        Path(self.card_path).write_text(self.rendered, encoding="utf-8")
        return

    @typechecked
    def compile_card(self) -> str:
        """
        Compiles the data card into an HTML file using the original Data Card Playbook compiler.

        Returns:
            str: The compiled HTML content of the data card.
        """
        output_html = Path(self.save_path) / f"{self.dataset_name}.html"
        subprocess.run(
            [
                "node",
                "convert.js",
                str(Path(self.card_path).resolve()),
                str(output_html.resolve())
            ],
            cwd=Path("src/curatedata/documentation/card-builder"),
            check=True,
            # shell=True
        )

        dist = Path("src/curatedata/documentation/card-builder") / "dist"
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
