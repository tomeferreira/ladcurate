"""
Module for generating HTML representations of patterns and their features.
"""
from typeguard import typechecked

@typechecked
def format_feature(name, value) -> str:
    """
    Formats a feature name and its value into a string representation.

    Args:
        name (str): The name of the feature.
        value (Any): The value of the feature, which can be None, a list, \
                     a dictionary, or a single values.
    Returns:
        str: A formatted string representing the feature and its value.
    """
    if value is None:
        return f"{name}: N/A"
    if isinstance(value, list):
        return f"{name}: {', '.join(str(v) for v in value)}"
    if isinstance(value, dict):
        return f"{name}: [{value['min']}, {value['max']}]"
    return f"{name}: {value}"

@typechecked
def get_patterns_html(pattern: dict, after_search: bool = False) -> str:
    """
    Returns an HTML representation of a pattern, including 
    its occurrence type, features, and optionally matching rows.

    Args:
        pattern (dict): A dictionary containing pattern information.
        after_search (bool): A flag indicating whether to include matching rows in the HTML.
    Returns:
        str: An HTML string representing the pattern.
    """
    if pattern["occurrence"] == "FREQUENT":
        color = "#2ca24c"
    elif pattern["occurrence"] == "INFREQUENT":
        color = "#e83838"
    else:
        raise ValueError(f"Unknown occurrence type: {pattern['occurrence']}")

    features_items = "".join(
        f"<li>{format_feature(name, val)}</li>"
        for name, val in pattern["features"].items()
    )

    html = (
        "<div style='display: flex; align-items: center; gap: 20px;'>"

        # Badge
        f"<div style='"
        f"min-width: 120px; height: 120px; "
        f"border: 4px solid {color}; border-radius: 50%;"
        f"display: flex; align-items: center; justify-content: center;"
        f"color: {color}; font-weight: bold; font-size: 20px;'>"
        f"{pattern['occurrence']}"
        f"</div>"
    )

    if after_search:
        html += (
            # Details
            "<div style='display: flex; flex-direction: column; gap: 4px;'>"
            f"<p style='margin: 0;'>Count: {pattern['count']}</p>"
            f"<p style='margin: 0;'>Percentage: {round(pattern['percentage'], 2)}%</p>"
            "<p style='margin: 0;'>Features:</p>"
            f"<ul style='margin: 0;'>{features_items}</ul>"
            "</div>"

            "</div>"
        )

        # --- Matching rows table ---
        if pattern["matching_rows"]:
            headers = pattern["matching_rows"][0].keys()
            table_html = (
                "<details style='margin-top: 12px;'>"
                "<summary style='cursor: pointer; font-weight: bold;'>"
                "Matching Rows (up to 5)</summary>"
                "<table style='border-collapse: collapse; "
                "margin-top: 6px; font-size: 13px;'>"
                "<tr>"
            )
            for col in headers:
                table_html += (
                    f"<th style='border: 1px solid #555; "
                    f"padding: 4px 10px; text-align: left;"
                    f"background-color: #2a2a2a;'>{col}</th>"
                )
            table_html += "</tr>"
            for row in pattern["matching_rows"]:
                table_html += "<tr>"
                for val in row.values():
                    table_html += "<td style='border: 1px solid #555;"
                    table_html += f"padding: 4px 10px;'>{val}</td>"
                table_html += "</tr>"
            table_html += "</table></details>"
            html += table_html
    else:
        html += (
            # Details
            "<div style='display: flex; flex-direction: column; gap: 4px;'>"
            "<p style='margin: 0;'>Features:</p>"
            f"<ul style='margin: 0;'>{features_items}</ul>"
            "</div>"

            "</div>"
        )

    return html
