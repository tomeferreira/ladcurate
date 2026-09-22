"""
Module for the report agent UI component.
"""
import streamlit as st

from src.curatedata.llm.report_agent.agent import make_agent, run_session
from src.curatedata.app.components.patterns import format_feature

def _prettify_report(report):
    """
    Similar function to the ```get_patterns_html``` function, but for the report.
    """
    html = ""

    occurrence_order = {"FREQUENT": 0, "INFREQUENT": 1}
    sorted_report = sorted(report.items(), key=lambda x: occurrence_order[x[1]["occurrence"]])

    for pattern, info in sorted_report:
        html += f"<h3 style='margin-top: 20px;'>{pattern}</h3>"

        if info["occurrence"] == "FREQUENT":
            color = "#2ca24c"
        elif info["occurrence"] == "INFREQUENT":
            color = "#e83838"
        else:
            raise ValueError(f"Unknown occurrence type: {info['occurrence']}")

        features_items = "".join(
            f"<li>{format_feature(name, val)}</li>"
            for name, val in info["features"].items()
        )

        html += (
            "<div style='display: flex; align-items: center; gap: 20px;'>"

            # Badge
            f"<div style='"
            f"min-width: 120px; height: 120px; "
            f"border: 4px solid {color}; border-radius: 50%;"
            f"display: flex; align-items: center; justify-content: center;"
            f"color: {color}; font-weight: bold; font-size: 20px;'>"
            f"{info['occurrence']}"
            f"</div>"

            # Features
            "<div style='display: flex; flex-direction: column; gap: 4px;'>"
            "<p style='margin: 0;'>Features:</p>"
            f"<ul style='margin: 0;'>{features_items}</ul>"
            "</div>"

            "</div>"
        )

        rows = ""
        for regional_node, local_nodes in info["nodes"].items():
            local_nodes_list = list(local_nodes.items())
            for i, (local_node, local_report) in enumerate(local_nodes_list):
                if i == 0:
                    rows += (
                        f"<tr>"
                        f"<td rowspan='{len(local_nodes_list)}' "
                        "style='padding: 4px 12px; text-align: center; vertical-align: middle; "
                        f"font-weight: bold; border-right: 1px solid #ccc;'>{regional_node}</td>"
                        f"<td style='padding: 4px 12px;'>{local_node}</td>"
                        f"<td style='padding: 4px 12px;'>{('-' if local_report is None else local_report['count'])}</td>"
                        f"<td style='padding: 4px 12px;'>{('-' if local_report is None else round(local_report['percentage'], 2))}%</td>"
                        f"</tr>"
                    )
                else:
                    rows += (
                        f"<tr>"
                        f"<td style='padding: 4px 12px;'>{local_node}</td>"
                        f"<td style='padding: 4px 12px;'>{('-' if local_report is None else local_report['count'])}</td>"
                        f"<td style='padding: 4px 12px;'>{('-' if local_report is None else round(local_report['percentage'], 2))}%</td>"
                        f"</tr>"
                    )

        html += (
            "<div style='margin-top: 8px;'>"
            "<table style='margin-top: 4px; border-collapse: collapse;'>"
            "<thead>"
            "<tr>"
            "<th style='padding: 4px 12px; text-align: left; border-right: 1px solid #ccc;'>Region</th>"
            "<th style='padding: 4px 12px; text-align: left;'>Node</th>"
            "<th style='padding: 4px 12px; text-align: left;'>Count</th>"
            "<th style='padding: 4px 12px; text-align: left;'>Percentage</th>"
            "</tr>"
            "</thead>"
            f"<tbody>{rows}</tbody>"
            "</table>"
            "</div>"
        )

    return html

def show_report_agent(node):
    """
    Function to show the report agent interface in the central node UI.

    Args:
        node: The central node object.
    """
    col1, col2 = st.columns([0.9, 0.1])
    col1.header("Report")
    with col2:
        report = st.session_state.final_report if \
            "final_report" in st.session_state else None
        st.write("")
        if report is not None:
            st.download_button(
                label="Download Report",
                data=report,
                file_name=f"{node.state['dataset_name']}_report.html",
                mime="text/html"
            )

    if st.button("Generate Agent Report", type="primary", width="stretch"):
        report = node.get_patterns_report()
        pretty_report = _prettify_report(report)

        st.session_state.pending_toast.append(
            {
                "text": "Agent report generation started. This may take a few moments.",
                "icon": "⏳"
            }
        )
        with st.spinner("Running agent to generate report..."):
            agent = make_agent(
                central_node=node,
                pattern_report=pretty_report,
                environment_structure=node.get_environment_structure(),
                logger=node.state["general_logger"],
                verbose=False
            )
            st.session_state.final_report = run_session(agent)
        st.session_state.pending_toast.append(
            {
                "text": "Agent report generation completed.",
                "icon": "✅"
            }
        )
        st.rerun()

    if "final_report" in st.session_state:
        with st.container(border=True):
            st.markdown(st.session_state.final_report, unsafe_allow_html=True)
