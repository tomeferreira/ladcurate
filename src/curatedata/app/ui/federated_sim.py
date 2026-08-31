"""
Functions related to the visualisation of the simulated federated learning
component of the application.
"""
import streamlit as st
import logging
import json
import copy
import math
import datetime as dt
import pandas as pd
from jsonschema import validate, ValidationError
from typeguard import typechecked
import plotly.express as px
import plotly.io as pio
import streamlit.components.v1 as components

from src.curatedata.app.components.setup_simulated_federated import setup_simulated_federated, setup_environment
from src.curatedata.app.core.federated_sim import generate_extra_patterns
from src.curatedata.app.helpers import handle_card_json_upload, reset_dataset, missing_pattern_modal, reset_state
from src.curatedata.utils.helpers import sort_patterns_by_occurrence, load_config
from src.curatedata.app.components.patterns import get_patterns_html
from src.curatedata.llm.report_agent.agent import make_agent, run_session

from core.federated_sim import import_env, export_env
from ui.profilling import show_profiling
from ui.visualisation import show_visualisation
from ui.data_issues import show_data_issues
from ui.data_card_editor import show_data_card_editor
from ui.data_card import show_data_card
from helpers import upload_dataset
from components.patterns import format_feature
from components.upload_extra_data import upload_extra_data

config = load_config()
log = logging.getLogger("streamlit_app")

@typechecked
def _get_average_samples_for_pattern(pattern_report: dict):
    """
    Receives a report with the pattern occurence amongst all nodes.
    Calculates the average number of samples that local nodes have for that pattern.
    """

    avg_samples = 0
    num_nodes = 0
    for _, local_nodes in pattern_report.items():
        for _, local_report in local_nodes.items():
            avg_samples += local_report["count"]
            num_nodes += 1
    if num_nodes > 0:
        avg_samples = avg_samples / num_nodes

    return math.ceil(avg_samples)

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

@st.dialog("Ignore Pattern", width='small')
def _ignore_pattern_modal(pattern, pattern_mode = "patterns"):
    st.warning(
        f"Are you sure you want to ignore the pattern ```{pattern['description']}```?\n"
        "This action cannot be undone."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Yes, ignore pattern", type="primary", width="stretch"):
            st.session_state.central_node.state[pattern_mode]["patterns"].remove(pattern)
            st.session_state.central_node.send_notification_to_all_nodes(
                {
                    "type": "PATTERN_REMOVED",
                    "pattern": pattern,
                    "timestamp": str(dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "message": 
                        f"Pattern '{pattern['description']}' has been removed by the central node.",
                    "id": st.session_state.central_node.notification_count
                }
            )
            st.session_state.central_node.notification_count += 1
            st.session_state.pending_toast.append(
                {
                    "text": f"Pattern '{pattern['description']}' ignored.",
                    "icon": "✅"
                }
            )
            st.rerun()
    with col2:
        if st.button("No, keep pattern", type="secondary", width="stretch"):
            st.rerun()

@st.dialog("Edit Pattern", width='medium')
def _edit_pattern_modal(pattern, p_id: int, pattern_mode = "patterns"):
    if "feature_info" not in st.session_state:
        st.session_state.feature_info = {
            col["name"]: {
                "type": col["type"],
                "description": col["description"],
                "categories": col["categories"] if col["type"] in ["Categorical", "Binary"] \
                              else None
            }
            for col in st.session_state.central_node.state["columns"]
        }
    if "edit_pattern" not in st.session_state \
        or p_id != st.session_state.edit_pattern.get("id", -1):
        st.session_state.edit_pattern = copy.deepcopy(pattern)

    st.session_state.edit_pattern["description"] = st.text_area(
        "Pattern Description",
        value=st.session_state.edit_pattern["description"],
        key="pattern_desc"
    )

    st.session_state.edit_pattern["occurrence"] = st.selectbox(
        "Pattern Occurrence",
        ["FREQUENT", "INFREQUENT"],
        index=["FREQUENT", "INFREQUENT"].index(st.session_state.edit_pattern["occurrence"]),
        key="pattern_occurrence"
    )

    col1, col2 = st.columns([0.6, 0.4])
    with col1:
        feature_to_add = st.selectbox(
            "Feature to add to pattern",
            options=[
                col["name"] for col in st.session_state.central_node.state["columns"]
                if col["name"] not in st.session_state.edit_pattern["features"]
            ],
            key="feature_to_add"
        )
    with col2:
        st.write("")
        st.write("")
        if st.button("Add feature to pattern", type="secondary", width="stretch"):
            st.session_state.edit_pattern["features"][feature_to_add] = None

    for i, (feature_name, feature_val) in enumerate(
        list(st.session_state.edit_pattern["features"].items())
    ):
        col1, col2, col3, col4 = st.columns([0.25, 0.5, 0.15, 0.1])
        with col1:
            st.write("")
            st.write("")
            st.markdown(f"**{feature_name}**")
        with col3:
            st.write("")
            st.write("")
            is_null = st.checkbox(
                "None",
                value=feature_val is None,
                key=f"{i}_null"
            )
        with col2:
            if is_null:
                feature_val = None
            elif st.session_state.feature_info[feature_name]["type"] in ["Categorical", "Binary"]:
                categories = st.session_state.feature_info[feature_name]["categories"].split(",")
                categories = [cat.split("-")[0].strip() for cat in categories]
                if isinstance(feature_val, list):
                    default_vals = [str(v) for v in feature_val if str(v) in categories]
                elif feature_val is not None and str(feature_val) in categories:
                    default_vals = [str(feature_val)]
                else:
                    default_vals = []
                feature_val = st.multiselect(
                    feature_name,
                    options=categories,
                    default=default_vals
                )
                if len(feature_val) == 1:
                    feature_val = feature_val[0]
                elif len(feature_val) == 0:
                    feature_val = None
            elif st.session_state.feature_info[feature_name]["type"] in [
                "Continuous Real", "Continuous Integer"
            ]:
                subcol1, subcol2 = st.columns(2)
                with subcol1:
                    min_val = st.number_input(
                        "Minimum",
                        step=1 if st.session_state.feature_info[feature_name]["type"] == "Continuous Integer" else None,
                        value= 0 if feature_val is None else feature_val.get("min", 0.0),
                        key=f"{i}_min"
                    )
                with subcol2:
                    max_val = st.number_input(
                        "Maximum",
                        step=1 if st.session_state.feature_info[feature_name]["type"] == "Continuous Integer" else None,
                        value= 0 if feature_val is None else feature_val.get("max", 1.0),
                        key=f"{i}_max"
                    )
                feature_val = {"min": min_val, "max": max_val}
        with col4:
            st.write("")
            st.write("")
            if st.button(
                "X",
                key=f"remove_{i}",
                type="secondary",
                width="stretch"
            ):
                del st.session_state.edit_pattern["features"][feature_name]
        if feature_name in st.session_state.edit_pattern["features"]:
            st.session_state.edit_pattern["features"][feature_name] = feature_val

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save changes", type="primary", width="stretch"):
            pattern = st.session_state.edit_pattern
            st.session_state.central_node.send_notification_to_all_nodes(
                {
                    "type": "PATTERN_EDIT",
                    "pattern": pattern,
                    "timestamp": str(dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "message": f"Pattern '{pattern['id']}' has been edited by the central node. "
                               f"New description: '{pattern['description']}'.",
                    "id": st.session_state.central_node.notification_count
                }
            )
            st.session_state.central_node.notification_count += 1
            for p in st.session_state.central_node.state[pattern_mode]["patterns"]:
                if p["id"] == pattern["id"]:
                    p["description"] = pattern["description"]
                    p["features"] = pattern["features"]
                    p["occurrence"] = pattern["occurrence"]
            st.session_state.pop("edit_pattern", None)
            st.rerun()
    with col2:
        if st.button("Back", type="secondary", width="stretch"):
            st.session_state.pop("edit_pattern", None)
            st.rerun()

@st.dialog("Create Pattern", width='medium')
def _create_pattern_modal(patterns):
    """
    Very similar to ```_edit_pattern_modal```, but for creating a new pattern.
    """
    if "feature_info" not in st.session_state:
        st.session_state.feature_info = {
            col["name"]: {
                "type": col["type"],
                "description": col["description"],
                "categories": col["categories"] if col["type"] in ["Categorical", "Binary"] \
                              else None
            }
            for col in st.session_state.central_node.state["columns"]
        }
    if "pattern_to_add" not in st.session_state:
        st.session_state.pattern_to_add = {
            "description": "",
            "occurrence": "FREQUENT",
            "features": {}
        }
    st.session_state.pattern_to_add["description"] = st.text_area(
        "Pattern Description",
        value=st.session_state.pattern_to_add["description"],
        key="pattern_desc"
    )

    st.session_state.pattern_to_add["occurrence"] = st.selectbox(
        "Pattern Occurrence",
        ["FREQUENT", "INFREQUENT"],
        index=["FREQUENT", "INFREQUENT"].index(st.session_state.pattern_to_add["occurrence"]),
        key="pattern_occurrence"
    )

    col1, col2 = st.columns([0.6, 0.4])
    with col1:
        feature_to_add = st.selectbox(
            "Feature to add to pattern",
            options=[
                col["name"] for col in st.session_state.central_node.state["columns"]
                if col["name"] not in st.session_state.pattern_to_add["features"]
            ],
            key="feature_to_add"
        )
    with col2:
        st.write("")
        st.write("")
        if st.button("Add feature to pattern", type="secondary", width="stretch"):
            st.session_state.pattern_to_add["features"][feature_to_add] = None

    for i, (feature_name, feature_val) in enumerate(
        list(st.session_state.pattern_to_add["features"].items())
    ):
        col1, col2, col3, col4 = st.columns([0.25, 0.5, 0.15, 0.1])
        with col1:
            st.write("")
            st.write("")
            st.markdown(f"**{feature_name}**")
        with col3:
            st.write("")
            st.write("")
            is_null = st.checkbox(
                "None",
                value=feature_val is None,
                key=f"{i}_null"
            )
        with col2:
            if is_null:
                feature_val = None
            elif st.session_state.feature_info[feature_name]["type"] in ["Categorical", "Binary"]:
                categories = st.session_state.feature_info[feature_name]["categories"].split(",")
                categories = [cat.split("-")[0].strip() for cat in categories]
                if isinstance(feature_val, list):
                    default_vals = [str(v) for v in feature_val if str(v) in categories]
                elif feature_val is not None and str(feature_val) in categories:
                    default_vals = [str(feature_val)]
                else:
                    default_vals = []
                feature_val = st.multiselect(
                    feature_name,
                    options=categories,
                    default=default_vals
                )
                if len(feature_val) == 1:
                    feature_val = feature_val[0]
                elif len(feature_val) == 0:
                    feature_val = None
            elif st.session_state.feature_info[feature_name]["type"] in [
                "Continuous Real", "Continuous Integer"
            ]:
                subcol1, subcol2 = st.columns(2)
                with subcol1:
                    min_val = st.number_input(
                        "Minimum",
                        step= 1 if st.session_state.feature_info[feature_name]["type"] == "Continuous Integer" else None,
                        value= 0 if feature_val is None else feature_val.get("min", 0.0),
                        key=f"{i}_min"
                    )
                with subcol2:
                    max_val = st.number_input(
                        "Maximum",
                        step=1 if st.session_state.feature_info[feature_name]["type"] == "Continuous Integer" else None,
                        value= 0 if feature_val is None else feature_val.get("max", 1.0),
                        key=f"{i}_max"
                    )
                feature_val = {"min": min_val, "max": max_val}
        with col4:
            st.write("")
            st.write("")
            if st.button(
                "X",
                key=f"remove_{i}",
                type="secondary",
                width="stretch"
            ):
                del st.session_state.pattern_to_add["features"][feature_name]
        if feature_name in st.session_state.pattern_to_add["features"]:
            st.session_state.pattern_to_add["features"][feature_name] = feature_val

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save changes", type="primary", width="stretch"):
            p_id = max([p["id"] for p in patterns]+[-1]) + 1
            st.session_state.pattern_to_add["id"] = p_id
            patterns.append(st.session_state.pattern_to_add)
            st.session_state.pop("pattern_to_add", None)
            st.rerun()
    with col2:
        if st.button("Back", type="secondary", width="stretch"):
            st.session_state.pop("pattern_to_add", None)
            st.rerun()

def _get_change_color(current, previous):
    """
    Returns CSS background color based on percentage change.
    """

    if previous is None:
        return "#ffffff"  # first timestamp / no comparison

    delta = current - previous

    if abs(delta) < 1e-9:
        return "#e0e0e0"  # unchanged

    # Cap intensity at 50 percentage points
    intensity = min(abs(delta) / 50.0, 1.0)

    if delta > 0:
        # Very light green → medium green
        green = int(230 - intensity * 80)
        return f"rgb({green},255,{green})"

    else:
        # Very light red → medium red
        red_green = int(230 - intensity * 80)
        return f"rgb(255,{red_green},{red_green})"

def _show_pattern_report(final_report: dict, regions: dict):
    timestamps = list(final_report.keys())

    # Collect patterns per timestamp
    ts_pattern_keys = {}

    # Global unique patterns
    global_patterns = []

    for ts in timestamps:
        ts_data = final_report[ts]
        seen_patterns = []

        for node_data in ts_data.values():
            for pk in node_data.keys():

                # Per timestamp
                if pk not in seen_patterns:
                    seen_patterns.append(pk)

                # Global
                if pk not in global_patterns:
                    global_patterns.append(pk)

        ts_pattern_keys[ts] = seen_patterns

    if len(global_patterns) == 0:
        st.info("No patterns detected yet. Run the simulation to see pattern reports here.")
        return

    # Global numbering
    pattern_number_map = {
        pk: f"Pattern {i+1}"
        for i, pk in enumerate(global_patterns)
    }

    # ── Build HTML ────────────────────────────────────────────────────────────
    html = """
    <style>
    .rot-wrapper {
        width: 100%;
        overflow-x: auto;
    }
    .rot-wrapper table { border-collapse: collapse; width: 100%; }
    .rot-wrapper th, .rot-wrapper td {
        border: 1px solid #bdc3cc; padding: 5px 9px;
        text-align: center; vertical-align: middle; white-space: nowrap;
    }
    .rot-wrapper .th-timestamp {
        background: #1a2233; color: #fff;
        font-size: 12px; font-weight: 600; letter-spacing: 0.04em;
    }
    .rot-wrapper .th-pattern {
        background: #2c3e6b; color: #e8edf5;
        font-weight: 600; font-size: 11px;
    }
    .rot-wrapper .th-corner { background: #f0f2f5; }
    .rot-wrapper .td-region {
        background: #e8edf5; font-weight: 600;
        color: #1a2233; font-size: 12px; min-width: 90px;
        position: sticky;
        left: 0;
        z-index: 2;
    }
    .rot-wrapper .td-local {
        background: #f7f8fa; color: #444;
        font-size: 12px; text-align: left; min-width: 100px;
        position: sticky;
        left: 108px;
        z-index: 2;
    }
    .rot-wrapper .td-data {
        font-size: 11px; color: #222; background: #fff; min-width: 110px;
    }
    .rot-wrapper tr:nth-child(even) .td-data { background: #fafbfc; }
    .rot-wrapper tr:hover .td-data { background: #eef2f9; }
    </style>
    <div class="rot-wrapper"><table>
    <thead>
        <tr>
        <th class="th-corner" colspan="2"></th>
    """

    for ts in timestamps:
        num_patterns = len(ts_pattern_keys[ts])
        html += f'<th class="th-timestamp" colspan="{num_patterns}">{ts}</th>'
    html += "</tr><tr><th class='th-corner'></th><th class='th-corner'></th>"

    # Pattern sub-headers - each timestamp gets its own labels
    for ts in timestamps:
        for pk in ts_pattern_keys[ts]:
            html += f'<th class="th-pattern">{pattern_number_map[pk]}</th>'
    html += "</tr></thead><tbody>"

    # Data rows
    for region, node_keys in regions.items():
        rowspan = len(node_keys)
        for i, node_key in enumerate(node_keys):
            local_label = node_key
            html += "<tr>"
            if i == 0:
                html += f'<td class="td-region" rowspan="{rowspan}">{region}</td>'
            html += f'<td class="td-local">{local_label}</td>'
            for j,ts in enumerate(timestamps):
                node_ts_data = final_report[ts].get(f"{region} - {node_key}", {})
                prev_ts = timestamps[j-1] if j > 0 else None
                for pk in ts_pattern_keys[ts]:
                    entry = node_ts_data.get(pk)
                    if entry:
                        if isinstance(entry["percentage"], str):
                            pct_value = None
                            pct_text = "-"
                            color = "#ffffff"
                            trend = ""
                        else:
                            pct_value = float(entry["percentage"])
                            pct_text = f"{pct_value:.2f}"

                            if prev_ts is not None:
                                previous_pct = final_report[prev_ts].get(f"{region} - {node_key}", {}).get(pk, {}).get("percentage", 0.0)
                                if previous_pct == "-" or isinstance(previous_pct, str):
                                    previous_pct = None
                            else:
                                previous_pct = None

                            ts_idx = timestamps.index(ts)
                            if ts_idx > 0:
                                prev_ts = timestamps[ts_idx - 1]

                                prev_node_data = final_report[prev_ts].get(
                                    f"{region} - {node_key}", {}
                                )

                                prev_entry = prev_node_data.get(pk)

                                if (
                                    prev_entry
                                    and not isinstance(prev_entry["percentage"], str)
                                ):
                                    previous_pct = float(prev_entry["percentage"])

                            color = _get_change_color(pct_value, previous_pct)
                            if previous_pct is not None:
                                delta = pct_value - previous_pct
                            else:
                                delta = None

                            if delta is None:
                                trend = ""
                            elif delta > 0:
                                trend = f" ▲ {delta:+.2f}"
                            elif delta < 0:
                                trend = f" ▼ {delta:+.2f}"
                            else:
                                trend = " ■ 0.00"
                        html += (
                            f'<td class="td-data" '
                            f'style="background-color:{color};">'
                            f'{entry["count"]} ({pct_text}%{trend})'
                            f'</td>'
                        )
                    else:
                        html += '<td class="td-data">-</td>'
            html += "</tr>"

    html += "</tbody></table></div>"

    with st.expander("📋 Pattern Legend", expanded=False):
        st.markdown("'**-**' - This pattern has not yet been accepted by this node\n")
        for pk, label in pattern_number_map.items():
            st.markdown(f"{label}: {pk}")
    st.components.v1.html(html, height=400, scrolling=True)

def _show_pattern_report_graph_per_pattern(final_report: dict, regions: dict):
    st.markdown("### Analysis of patterns over time")

    timestamps = list(final_report.keys())

    # Collect patterns per timestamp
    ts_pattern_keys = {}

    # Global unique patterns
    global_patterns = []

    for ts in timestamps:
        ts_data = final_report[ts]
        seen_patterns = []

        for node_data in ts_data.values():
            for pk in node_data.keys():

                # Per timestamp
                if pk not in seen_patterns:
                    seen_patterns.append(pk)

                # Global
                if pk not in global_patterns:
                    global_patterns.append(pk)

        ts_pattern_keys[ts] = seen_patterns

    # Global numbering
    pattern_number_map = {
        pk: f"Pattern {i+1}"
        for i, pk in enumerate(global_patterns)
    }

    pattern_list = [f"Pattern {i+1}" for i in range(len(global_patterns))]

    if len(pattern_list) == 0:
        st.info("No patterns to display yet.")
        return

    tabs = st.tabs(pattern_list)
    for tab, pk in zip(tabs, global_patterns):
        with tab:
            st.markdown(f"### {pattern_number_map[pk]}: {pk}")

            data = []
            for region, node_keys in regions.items():
                for node_key in node_keys:
                    for ts in timestamps:
                        node_ts_data = final_report[ts].get(f"{region} - {node_key}", {})
                        entry = node_ts_data.get(pk)
                        if entry:
                            data.append({
                                "Timestamp": ts,
                                "Node": f"{region} - {node_key}",
                                "Count": entry["count"] if isinstance(entry["count"], int) \
                                         else None,
                                "Percentage": entry["percentage"] if \
                                              isinstance(entry["count"], int) else None
                            })
                        else:
                            data.append({
                                "Timestamp": ts,
                                "Node": f"{region} - {node_key}",
                                "Count": 0,
                                "Percentage": 0.0
                            })
            df = pd.DataFrame(data)
            fig = px.line(
                df,
                x="Timestamp",
                y="Percentage",
                color="Node",
                markers=True,
                title=f"Percentage of samples with {pattern_number_map[pk]} in each node",
                range_y=[0, min(100, df["Percentage"].max() * 1.2)]
            )
            st.plotly_chart(fig, width='stretch', key=f"pattern_graph_{pk}")

def _render_scrollable_pies(figs: list, chart_size: int = 320, row_height: int = 420, bottom_gap: int = 24):
    """Render a list of Plotly figures as a horizontally scrollable row
    with a fixed minimum size per chart."""
    charts_html = ""
    for fig in figs:
        fig.update_layout(
            width=chart_size,
            height=chart_size,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        chart_html = pio.to_html(fig, include_plotlyjs=False, full_html=False)
        charts_html += f"""
        <div style="flex: 0 0 auto; width: {chart_size}px; margin-right: 16px;">
            {chart_html}
        </div>
        """

    total_width = len(figs) * (chart_size + 16)

    html = f"""
    <html>
    <head>
      <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
      <style>
        html, body {{
            margin: 0;
            padding: 0;
            height: 100%;
            overflow: hidden;
        }}
        .scroll-row {{
            display: flex;
            flex-wrap: nowrap;
            overflow-x: scroll;
            overflow-y: hidden;
            width: 100%;
            height: {row_height}px;
            box-sizing: border-box;
        }}
        .scroll-row::-webkit-scrollbar {{
            height: 10px;
        }}
        .scroll-row::-webkit-scrollbar-thumb {{
            background-color: rgba(128,128,128,0.5);
            border-radius: 5px;
        }}
        .inner {{
            display: flex;
            flex-wrap: nowrap;
            width: {total_width}px;
        }}
      </style>
    </head>
    <body>
        <div class="scroll-row">
            <div class="inner">
                {charts_html}
            </div>
        </div>
    </body>
    </html>
    """
    components.html(html, height=row_height + bottom_gap + 10, scrolling=False)


def _show_pattern_report_graph_per_node(final_report: dict, regions: dict, unique_nodes: list):
    st.markdown("### Analysis of patterns per node")

    st.markdown(
        """
        <style>
        div[data-baseweb="tab-list"] {
            flex-wrap: nowrap;
            overflow-x: auto;
            overflow-y: hidden;
        }
        div[data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
            white-space: nowrap;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    timestamps = list(final_report.keys())
    ts_pattern_keys = {}
    global_patterns = []
    for ts in timestamps:
        ts_data = final_report[ts]
        seen_patterns = []
        for node_data in ts_data.values():
            for pk in node_data.keys():
                if pk not in seen_patterns:
                    seen_patterns.append(pk)
                if pk not in global_patterns:
                    global_patterns.append(pk)
        ts_pattern_keys[ts] = seen_patterns

    if len(global_patterns) == 0:
        st.info("No patterns to display yet.")
        return

    pattern_number_map = {
        pk: f"Pattern {i+1}"
        for i, pk in enumerate(global_patterns)
    }

    plotly_colors = px.colors.qualitative.Plotly
    color_discrete_map = {
        f"Pattern {i+1}": plotly_colors[i % len(plotly_colors)]
        for i in range(len(global_patterns))
    }

    tabs = st.tabs(unique_nodes)
    for tab, node_key in zip(tabs, unique_nodes):
        with tab:
            st.markdown(f"### {node_key}")
            data = []
            for region, node_keys in regions.items():
                for nk in node_keys:
                    if node_key == f"{region} - {nk}":
                        for ts in timestamps:
                            node_ts_data = final_report[ts].get(node_key, {})
                            for pk in ts_pattern_keys[ts]:
                                entry = node_ts_data.get(pk)
                                if entry:
                                    data.append({
                                        "Timestamp": ts,
                                        "Pattern": pattern_number_map[pk],
                                        "Count": entry["count"] if isinstance(entry["count"], int) else None,
                                        "Percentage": entry["percentage"] if isinstance(entry["count"], int) else None
                                    })
                                else:
                                    data.append({
                                        "Timestamp": ts,
                                        "Pattern": pattern_number_map[pk],
                                        "Count": 0,
                                        "Percentage": 0.0
                                    })
            df = pd.DataFrame(data)
            with st.container(border=True):
                figs = []
                for ts in timestamps:
                    ts_df = df[df["Timestamp"] == ts]
                    fig = px.pie(
                        ts_df,
                        names="Pattern",
                        values="Count",
                        title=f"{ts}",
                        color="Pattern",
                        color_discrete_map=color_discrete_map
                    )
                    figs.append(fig)
                _render_scrollable_pies(figs, chart_size=500, row_height=500)

@st.dialog("Pattern Sending Interface", width="medium")
def _show_pattern_sending_interface(state, pattern):
    report = state.central_node.get_patterns_report()
    structure = state.central_node.get_environment_structure_dict()

    pattern_report = report.get(pattern["description"], {})

    header1, header2, header3, header4 = st.columns([0.3, 0.3, 0.2, 0.2])

    header1.markdown("**Regional Node**")
    header2.markdown("**Local Node**")
    header3.markdown("**Present**")
    header4.markdown("**Select**")

    st.divider()

    selected_nodes = []

    for regional_name, regional_nodes in structure.items():
        for local_node in regional_nodes:

            present = (
                regional_name in pattern_report.get("nodes", {})
                and local_node in pattern_report["nodes"][regional_name]
                and pattern_report["nodes"][regional_name][local_node] is not None
            )

            c1, c2, c3, c4 = st.columns([0.3, 0.3, 0.2, 0.2])

            c1.write(regional_name)
            c2.write(local_node)

            c3.checkbox(
                "",
                value=present,
                disabled=True,
                key=f"present_{regional_name}_{local_node}"
            )

            selected = c4.checkbox(
                "",
                key=f"select_{regional_name}_{local_node}",
                disabled=present
            )

            if selected:
                selected_nodes.append((regional_name, local_node))

    st.divider()

    if st.button(
        f"Send to {len(selected_nodes)} selected nodes",
        type="primary",
        width="stretch",
        disabled=len(selected_nodes) == 0
    ):
        for regional_name, local_node in selected_nodes:
            notification = {
                "type": "NEW_PATTERN",
                "origin_node": "Central node",
                "pattern": pattern,
                "message": (
                    f"New pattern '{pattern['description']}' received "
                    f"from Central node. Consider reviewing and adding "
                    f"it to the environment if relevant."
                ),
                "id": state.central_node.notification_count,
                "timestamp": dt.datetime.now(
                    dt.timezone.utc
                ).strftime("%Y-%m-%d %H:%M:%S")
            }

            state.central_node.notification_count += 1

            state.central_node.send_notification_to_node(
                regional_name,
                local_node,
                notification
            )

        st.session_state.pending_toast.append({
            "text": f"Pattern sent to {len(selected_nodes)} nodes.",
            "icon": "✅"
        })

        st.rerun()

def _format_undecteted_pattern(undetected_pattern):

    feature_html = ""
    for feature, value in undetected_pattern["features"].items():
        if value is None:
            feature_html += f"<li><b>{feature}</b>: None</li>"
        elif isinstance(value, dict) and "min" in value and "max" in value:
            feature_html += f"<li><b>{feature}</b>: {value['min']} to {value['max']}</li>"
        elif isinstance(value, list):
            feature_html += f"<li><b>{feature}</b>: {', '.join(map(str, value))}</li>"
        else:
            feature_html += f"<li><b>{feature}</b>: {value}</li>"

    return (
            "<div style='display: flex; flex-direction: column; gap: 4px;'>"
            "<p style='margin: 0;'>Features:</p>"
            f"<ul style='margin: 0;'>{feature_html}</ul>"
            "</div>"

            "</div>"
        )

def show_notifications(node, is_central=False):
    st.markdown("## Notifications")

    st.markdown("""
        <style>
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 100%;
        }
        </style>
    """, unsafe_allow_html=True)

    with st.container(border=True, height=400):
        if "notifications" not in node.state or len(node.state["notifications"]) == 0:
            st.markdown(
                "<div style='text-align:center; color:#888;'>No notifications at the moment.</div>",
                unsafe_allow_html=True
            )
        else:
            for i, notification in enumerate(node.state["notifications"]):
                if notification["type"] == "NEW_PATTERN":
                    if notification["pattern"] in node.state["patterns"]["patterns"]:
                        node.state["notifications"] = [
                            n for n in node.state["notifications"]
                            if n["id"] != notification["id"]
                        ]
                        continue
                if notification["type"] in ["PATTERN_EDIT", "PATTERN_REMOVED"]:
                        pattern = next(
                            (
                                p for p in node.state["patterns"]["patterns"]
                                if p["id"] == notification["pattern"]["id"]
                            ),
                            None
                        )
                        if pattern is None:
                            node.state["notifications"] = [
                                n for n in node.state["notifications"]
                                if n["id"] != notification["id"]
                            ]
                            continue
                with st.container(border=True):
                    icon_col, text_col = st.columns([0.05, 0.95])

                    with icon_col:
                        if notification["type"] == "MISSING_PATTERN":
                            st.markdown("⚠️")
                        if notification["type"] == "NEW_PATTERN":
                            st.markdown("🆕")
                        if notification["type"] == "PATTERN_EDIT":
                            st.markdown("✏️")
                        if notification["type"] == "PATTERN_REMOVED":
                            st.markdown("❌")

                    with text_col:
                        time_subcol, message_subcol, ignore_col, accept_col = st.columns(
                            [0.1, 0.7, 0.1, 0.1]
                        )

                        with time_subcol:
                            st.markdown(
                                f"<div style='text-align:center; color:#888; font-size:0.8rem;'>"
                                f"{notification['timestamp']}</div>",
                                unsafe_allow_html=True
                            )
                        with message_subcol:
                            st.markdown(
                                f"<div style='text-align:center;'>{notification['message']}</div>",
                                unsafe_allow_html=True
                            )
                        with ignore_col:
                            if st.button(
                                "Ignore",
                                key=f"ignore_noti_{i}",
                                type="secondary",
                                width="stretch"
                            ):
                                node.state["notifications"] = [
                                    n for n in node.state["notifications"]
                                    if n["id"] != notification["id"]
                                ]
                                st.rerun()
                        with accept_col:
                            if st.button(
                                "Accept",
                                key=f"accept_noti_{i}",
                                type="primary",
                                width="stretch"
                            ):
                                if notification["type"] == "MISSING_PATTERN":
                                    missing_pattern_modal(
                                        node,
                                        notification["pattern"],
                                        notification
                                    )
                                if notification["type"] == "NEW_PATTERN":
                                    noti = copy.deepcopy(notification)
                                    noti["pattern"]["id"] = max(
                                        [p["id"] for p in node.state["patterns"]["patterns"]]+[-1]
                                    ) + 1
                                    node.state["patterns"]["patterns"].append(
                                        noti["pattern"]
                                    )
                                    node.state["notifications"].remove(notification)
                                    if is_central:
                                        node.send_notification_to_all_nodes(notification)
                                    else:
                                        node.state.pop("undetected_patterns", None)
                                        node.state.pop("context_report", None)
                                    st.rerun()
                                if notification["type"] == "PATTERN_EDIT":
                                    pattern = next(
                                        (
                                            p for p in node.state["patterns"]["patterns"] \
                                                if p["id"] == notification["pattern"]["id"]
                                        ),
                                        None
                                    )
                                    if pattern is not None:
                                        pattern["description"] = notification["pattern"]["description"]
                                        pattern["features"] = notification["pattern"]["features"]
                                        pattern["occurrence"] = notification["pattern"]["occurrence"]
                                        node.state["notifications"].remove(notification)
                                        if is_central:
                                            node.send_notification_to_all_nodes(notification)
                                        else:
                                            node.state.pop("undetected_patterns", None)
                                            node.state.pop("context_report", None)
                                        st.rerun()
                                if notification["type"] == "PATTERN_REMOVED":
                                    pattern = next(
                                        (
                                            p for p in node.state["patterns"]["patterns"] \
                                                if p["id"] == notification["pattern"]["id"]
                                        ),
                                        None
                                    )
                                    if pattern is not None:
                                        node.state["patterns"]["patterns"].remove(pattern)
                                        node.state["notifications"].remove(notification)
                                        if is_central:
                                            node.send_notification_to_all_nodes(notification)
                                        else:
                                            node.state.pop("undetected_patterns", None)
                                            node.state.pop("context_report", None)
                                        st.rerun()

def show_federated_sim():
    """
    Shows the interface for the simulated federated learning component of the application.
    This includes the following situations:
    - If the environment is not set up, it shows the setup interface;
    - If the environment is set up but no node is selected, it
    shows an overview of the environment and the identified patterns;
    - If a node is selected, it shows the interface for that node, which is similar
    to the one shown in the non-federated part of the application.
    """
    if "pending_toast" in st.session_state:
        if len(st.session_state.pending_toast) > 0:
            toast_info = st.session_state.pop("pending_toast")
            for toast in toast_info:
                st.toast(toast["text"], icon=toast.get("icon", "ℹ️"), duration="long")
            st.session_state.pending_toast = []

    if "selected_node" in st.session_state:
        reg_name = st.session_state.selected_node.split(" - ")[0]
        local_name = st.session_state.selected_node.split(" - ")[1]
        reg_node = next(
            (reg_node for reg_node in st.session_state.central_node.get_regional_nodes()
             if reg_node.name == reg_name),
            None
        )
        if reg_node is None:
            st.error(f"Regional node '{reg_name}' not found.")
            return

        node = next(
            (local_node for local_node in reg_node.get_local_nodes()
             if local_node.name == local_name),
            None
        )
        if node is None:
            st.error(f"Local node '{local_name}' not found in regional node '{reg_name}'.")
            return

        log.info("[UI] Displaying interface for selected node: %s.", st.session_state.selected_node)
        st.markdown(
            f"<h1 style='text-align:center;'>Interface for {st.session_state.selected_node}</h1>",
            unsafe_allow_html=True
        )

        st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #111; }
    [data-testid="stSidebar"] * { color: #ccc !important; }
    .block-container { padding-top: 1.5rem; }
    h1, h2, h3 { font-family: Georgia, serif; }
    .section-header {
        font-size: 0.65rem;
        letter-spacing: 0.25em;
        text-transform: uppercase;
        color: #888;
        margin-bottom: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

        if "dataset" not in node.state or node.state["dataset"] is None:
            upload_dataset(node.state, f"reg_{reg_node.id}_local_{node.id}")
            if "dataset" in node.state and node.state["dataset"] is not None:
                st.rerun()

        with st.sidebar:

            if st.button("Back to overview", type="primary", width="stretch"):
                st.session_state.pop("selected_node", None)
                st.session_state.pop("last_uploaded_card", None)
                st.rerun()

            if "dataset" in node.state and node.state["dataset"] is not None:

                if st.button("Upload Additional Data", type="secondary", width="stretch"):
                    upload_extra_data(reg_node, node, log)

            else:
                st.session_state.page = None

            if "logger" in node.state and node.state["logger"].dataset_version > 1:
                st.button(
                    "Rolback Dataset",
                    on_click=lambda n=node: reset_dataset(state=n.state),
                    width="stretch",
                    type="secondary"
                )
                pass

            if "dataset" in node.state and node.state["dataset"] is not None:

                csv = node.state["dataset"].to_csv(index=False)

                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"{node.state["card_json"]["summary"]["dataset_name"]}.csv",
                    mime="text/csv",
                    width="stretch"
                )

                card = st.file_uploader(
                    "Upload Card",
                    type=["json"],
                    key="card_uploader",
                    help="Upload a JSON file to update the data card with its contents.\n" +
                        "The JSON should follow the same structure as the one " + 
                        "exported from the data card page. " +
                        "Fields such as data statistics will be updated " + 
                        "to reflect the current dataset."
                )

                if card is not None and st.session_state.get("last_uploaded_card") != card.file_id:
                    with st.spinner("Loading card..."):
                        try:
                            with open(
                                config["paths"]["schemas"]["card"],
                                "r",
                                encoding="utf-8"
                            ) as f:
                                schema = json.load(f)
                            card_json = json.load(card)
                            validate(instance=card_json, schema=schema)

                            node.state["card_json"] = card_json
                            st.session_state.last_uploaded_card = card.file_id
                            handle_card_json_upload(node.state)

                        except ValidationError as e:
                            st.error(f"Invalid card format: {e.message}")

                if "dataset" in node.state and node.state["dataset"] is not None:
                    st.markdown("### Navigate")
                    st.session_state.page = st.radio(
                        "Navigation",
                        ["Notifications", "Data Profiling", "Visualisation",
                         "Data Issues", "Data Card Editor", "Data Card"],
                        label_visibility="collapsed"
                    )


        if "page" not in st.session_state:
            st.session_state.page = "Data Profiling"

        if st.session_state.page == "Data Profiling":
            log.info("[General] Showing data profiling page.")
            show_profiling(node.state, node)
        elif st.session_state.page == "Visualisation":
            log.info("[General] Showing visualisation page.")
            show_visualisation(node.state)
        elif st.session_state.page == "Data Issues":
            log.info("[General] Showing data issues page.")
            show_data_issues(node.state)
        elif st.session_state.page == "Data Card Editor":
            log.info("[General] Showing data card editor page.")
            show_data_card_editor(node.state)
        elif st.session_state.page == "Data Card":
            log.info("[General] Showing data card page.")
            show_data_card(node.state)
        elif st.session_state.page == "Notifications":
            log.info("[General] Showing notifications page.")
            show_notifications(node)

    else:
        log.info("[UI] Displaying Simulated Distributed Learning interface.")

        st.markdown(
            "<h1 style='text-align:center;'>Simulated Distributed Learning</h1>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<p style='text-align:center; color:#888; font-size:1rem; " +
            "letter-spacing:0em;'> " +
            "This mode simulates a federated learning environment with multiple nodes. " +
            "Each node has its own dataset and data card, but they represent to the "
            "same problem.</p>",
            unsafe_allow_html=True
        )

        st.divider()

        with st.sidebar:
            if st.button("Reset Environment", type="primary", width="stretch"):
                reset_state()

        if "setup_done" not in st.session_state or not st.session_state.setup_done:
            setup_simulated_federated()
        else:
            tab_gen, tab_notifications, tab_characteristics, tab_pattern, tab_struct, tab_report = st.tabs(
                ["General", "Notifications", "Characteristics", "Patterns", "Structure", "Report"]
            )
            with tab_gen:
                col1, divider , col2 = st.columns([4.9,0.2,16.9])

                with col1:
                    st.header("General Overview")

                    general_data = {
                        "Metric": [
                            "Nº of Regional Nodes", "Nº of Local Nodes", "Nº of Empty Local Nodes"
                        ],
                        "Value": [
                            len(st.session_state.central_node.regional_nodes),
                            sum(
                                len(reg_node.get_local_nodes())
                                for reg_node in st.session_state.central_node.get_regional_nodes()
                            ),
                            sum(
                                1
                                for reg_node in st.session_state.central_node.get_regional_nodes()
                                for local_node in reg_node.get_local_nodes()
                                if not local_node.state.get("is_setup", False)
                            )
                        ]
                    }
                    st.dataframe(
                        general_data,
                        width="stretch",
                        hide_index=True,
                        column_config={
                                "Metric": st.column_config.Column(label="general_metric_column"),
                                "Value": st.column_config.Column(label="general_value_column"),
                            }
                    )

                with divider:
                    st.html(
                        '''
                            <div class="divider-vertical-line"></div>
                            <style>
                                .divider-vertical-line {
                                    border-left: 2px solid rgba(49, 51, 63, 0.2);
                                    height: 400px;
                                    margin: auto;
                                }
                            </style>
                        '''
                    )

                with col2:
                    st.header("Statistics Overview")

                    stats = st.session_state.central_node.get_stats_for_nodes()

                    feature = st.selectbox(
                        "Select a feature to view its statistics",
                        options=[s["name"] for s in st.session_state.central_node.state["columns"]],
                        key="selected_feature"
                    )

                    feature_info = next(
                        (s for s in st.session_state.central_node.state["columns"] if s["name"] == feature),
                        None,
                    )

                    # Guard against missing feature info
                    if not feature_info:
                        st.warning(f"Feature info for '{feature}' not found.")

                    elif feature_info.get("type") in ["Categorical", "Binary"]:
                        rows = []
                        for regional_node, local_nodes in stats.items():
                            for local_node, local_stats in local_nodes.items():
                                feature_stats = local_stats["variables"].get(feature, {})
                                vc = feature_stats.get("value_counts_index_sorted", None)
                                if vc is None:
                                    continue

                                node_label = f"{regional_node} / {local_node}"
                                for category, count in vc.items():
                                    rows.append({"node": node_label, "category": category, "count": count})

                        if rows:
                            df = pd.DataFrame(rows)

                            fig = px.bar(
                                df,
                                x="category",
                                y="count",
                                color="node",
                                barmode="overlay",
                                opacity=0.6,
                                title=f"Distribution of {feature} by node"
                            )
                            fig.update_layout(legend_title_text="Node (click to toggle)")
                            st.plotly_chart(fig, width='stretch',key="categorical_feature_plot")
                        else:
                            st.warning(f"No data found for '{feature}'.")

                    else:
                        rows = []
                        for regional_node, local_nodes in stats.items():
                            for local_node, local_stats in local_nodes.items():
                                feature_stats = local_stats["variables"].get(feature, {})
                                hist = feature_stats.get("histogram")
                                if hist is None:
                                    continue

                                counts, bin_edges = hist
                                bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]

                                node_label = f"{regional_node} / {local_node}"
                                for center, count in zip(bin_centers, counts):
                                    rows.append({"node": node_label, "bin_center": center, "count": count})

                        if rows:
                            df = pd.DataFrame(rows)

                            fig = px.bar(
                                df,
                                x="bin_center",
                                y="count",
                                color="node",
                                barmode="overlay",
                                opacity=0.6,
                                title=f"Distribution of {feature} by node",
                            )
                            fig.update_layout(
                                xaxis_title=feature,
                                yaxis_title="count",
                                bargap=0.02,
                                legend_title_text="Node (click to toggle)",
                            )
                            st.plotly_chart(fig, width='stretch', key="numerical_feature_plot")
                        else:
                            st.warning(f"No data found for '{feature}'.")


                st.header("Pattern Occurrence over time:")

                if "report_over_time" not in st.session_state.central_node.state:
                    st.session_state.central_node.state["report_over_time"] = []

                if st.button(
                    "Add current report to history",
                    type="secondary",
                    width="stretch"
                ):
                    current_report = st.session_state.central_node.get_patterns_report()
                    record = {
                        "timestamp": str(
                            str(dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
                        ),
                        "report": current_report
                    }
                    st.session_state.central_node.state["report_over_time"].append(record)
                    st.rerun()

                if len(st.session_state.central_node.state["report_over_time"])>0:
                    col1, col2 = st.columns([0.8,0.2])
                    with col1:
                        st.selectbox(
                            "Select a report to remove from history",
                            options=[
                                record['timestamp'] for record in st.session_state.central_node.state["report_over_time"]
                            ],
                            key="report_to_remove"
                        )
                    with col2:
                        if st.button(
                            "Remove selected report",
                            type="secondary",
                            width="stretch",
                            disabled=len(st.session_state.central_node.state["report_over_time"]) == 0
                        ):
                            st.session_state.central_node.state["report_over_time"] = [
                                record for record in st.session_state.central_node.state["report_over_time"]
                                if record["timestamp"] != st.session_state.report_to_remove
                            ]
                            st.rerun()

                if len(st.session_state.central_node.state["report_over_time"]) != 0:
                    unique_nodes = []
                    final_report = {}
                    regions = {}
                    for record in st.session_state.central_node.state["report_over_time"]:
                        timestamp = record["timestamp"]
                        final_report[timestamp] = {}
                        for description, pattern_info in record["report"].items():
                            for regional_node, local_nodes in pattern_info["nodes"].items():
                                regions[regional_node] = local_nodes.keys()
                                for local_node in local_nodes.keys():
                                    if f"{regional_node} - {local_node}" not in unique_nodes:
                                        unique_nodes.append(f"{regional_node} - {local_node}")
                                    if f"{regional_node} - {local_node}" not in final_report[timestamp]:
                                        final_report[timestamp][f"{regional_node} - {local_node}"] = {
                                            description: {
                                                "occurrence": pattern_info["occurrence"],
                                                "count": '-' if local_nodes[local_node] is None else local_nodes[local_node]["count"],
                                                "percentage": '-' if local_nodes[local_node] is None else local_nodes[local_node]["percentage"]
                                            }
                                        }
                                    else:
                                        final_report[timestamp][f"{regional_node} - {local_node}"][description] = {
                                            "occurrence": pattern_info["occurrence"],
                                            "count": '-' if local_nodes[local_node] is None else local_nodes[local_node]["count"],
                                            "percentage": '-' if local_nodes[local_node] is None else local_nodes[local_node]["percentage"]
                                        }
                    # ── Derive structure ──────────────────────────────────────────────────────
                    _show_pattern_report(final_report, regions)

                    _show_pattern_report_graph_per_pattern(final_report, regions)

                    _show_pattern_report_graph_per_node(final_report, regions, unique_nodes)

                if st.button(
                    "Notify local nodes about missing patterns",
                    type="secondary",
                    width="stretch",
                    disabled= len(st.session_state.central_node.state.get("report_over_time", [])) == 0
                ):
                    pattern_data = st.session_state.central_node.state["report_over_time"][-1]["report"]
                    notifications_sent = 0
                    for pattern, pattern_info in pattern_data.items():
                        skip_notification = False
                        for regional_node, local_nodes in pattern_info["nodes"].items():
                            if skip_notification:
                                break
                            for local_node, local_info in local_nodes.items():
                                if skip_notification:
                                    break
                                if local_info["count"] == 0:
                                    pattern_aux = pattern_info.copy()
                                    pattern_aux["description"] = pattern
                                    num_samples = _get_average_samples_for_pattern(
                                        pattern_info["nodes"]
                                    )
                                    if num_samples > 0:
                                        notification = {
                                            "type": "MISSING_PATTERN",
                                            "pattern": pattern_aux,
                                            "occurrence": pattern_info["occurrence"],
                                            "message": f"The pattern '{pattern}' has not been "
                                                       "found in your local dataset. Do you wish "
                                                       f"to fill this gap with {num_samples} "
                                                       "samples?",
                                            "num_samples": num_samples,
                                            "timestamp": str(
                                                dt.datetime.now(
                                                    dt.timezone.utc
                                                ).strftime("%Y-%m-%d %H:%M:%S")
                                            ),
                                            "id": st.session_state.central_node.notification_count
                                        }
                                        st.session_state.central_node.send_notification_to_node(
                                            regional_name=regional_node,
                                            local_name=local_node,
                                            notification=notification
                                        )
                                        st.session_state.central_node.notification_count += 1
                                        notifications_sent += 1
                                    else:
                                        st.session_state.pending_toast.append(
                                            {
                                                "text": f"The pattern '{pattern}' has not been "
                                                        "found in your local nodes, so no samples "
                                                        "size estimation can be made, and local "
                                                        "nodes will not be notified.",
                                                "icon": "⚠️"
                                            }
                                        )
                                        skip_notification = True
                    if notifications_sent > 0:
                        st.session_state.pending_toast.append(
                            {
                                "text": "Local nodes notified about missing patterns.",
                                "icon": "✅"
                            }
                        )
                    else:
                        st.session_state.pending_toast.append(
                            {
                                "text": "No missing patterns found in local nodes, "
                                        "so no notifications sent.",
                                "icon": "✅"
                            }
                        )
                    st.rerun()

            with tab_characteristics:
                st.header("Environment characteristics")

                dataset_name_temp = st.text_input(
                    "Problem / Dataset Name",
                    value=st.session_state.central_node.state.get("dataset_name", ""),
                    placeholder="What is the problem or dataset that "
                                "this simulation will be based on?"
                )

                context_temp = st.text_area(
                    "Description / Context",
                    value=st.session_state.central_node.state.get("context", ""),
                    placeholder="Describe the context of this simulation..."
                )

                with st.expander("Features", expanded=True):
                    st.markdown(
                        "Add the features that the datasets will contain. "
                        "Additionally, provide a type, description and categories (when relevant)."
                    )
                    columns = st.session_state.central_node.state.get("columns", []).copy()
                    for col in columns:
                        with st.expander(f"Feature: {col['name']}", expanded=False):
                            col1, col2 = st.columns([0.7, 0.3])
                            with col1:
                                col["name"] = st.text_input(
                                    "Feature Name",
                                    value=col["name"],
                                    key=f"feature_name_{col['id']}"
                                )
                            with col2:
                                st.write("")
                                st.write("")
                                if st.button("Remove Feature", type='secondary', width="stretch", key=f"remove_feature_{col['id']}"):
                                    st.session_state.central_node.state["columns"].remove(col)
                                    st.rerun()
                            col["type"] = st.selectbox(
                                "Feature Type",
                                ["Categorical", "Binary", "Continuous Real", "Continuous Integer"],
                                index = ["Categorical", "Binary",
                                        "Continuous Real", "Continuous Integer"].index(col["type"]),
                                key=f"feature_type_{col['id']}"
                            )
                            col["description"] = st.text_input(
                                "Feature Description",
                                value=col.get("description", ""),
                                placeholder="Describe what this feature represents...",
                                key=f"feature_desc_{col['id']}"
                            )

                            if col["type"] in ["Categorical", "Binary"]:
                                col["categories"] = st.text_input(
                                    "Feature Categories",
                                    value=col.get("categories", ""),
                                    placeholder="List the categories for this feature strictly "
                                                "following the format: "
                                                "category1-description1, category2-...",
                                    key=f"feature_cats_{col['id']}"
                                )
                    if st.button("Add Feature", type='secondary', width="stretch"):
                        st.session_state.central_node.state["columns"].append(
                            {
                                "name": f"Feature {max([col["id"] for col in st.session_state.central_node.state["columns"]]+[-1]) + 1}",
                                "type": "Categorical",
                                "description": "",
                                "categories": "",
                                "id": max([col["id"] for col in st.session_state.central_node.state["columns"]]+[-1]) + 1
                            }
                        )
                        st.rerun()

                if st.button("Save Changes", type="primary", width="stretch"):
                    st.session_state.central_node.state["dataset_name"] = dataset_name_temp
                    st.session_state.central_node.state["context"] = context_temp
                    st.session_state.central_node.state["columns"] = columns
                    #### Temp,
                    #### deveria enviar uma notificação para os locais,
                    #### e estes poderiam, ou não, aceitar
                    st.session_state.central_node.update_shared()
                    ####
                    st.session_state.pending_toast.append(
                        {
                            "text": "Environment characteristics updated.",
                            "icon": "✅"
                        }
                    )
                    st.rerun()

            with tab_struct:
                col1, col2, col3 = st.columns([0.6, 0.3, 0.1])
                with col1:
                    st.header("Environment structure")
                with col2:
                    import_env()
                with col3:
                    st.write("")
                    st.write("")
                    export_env()

                col1, col2 = st.columns([0.9,0.1])
                with col1:
                    selected_node = st.selectbox(
                        "Select a node to go to its interface",
                        options=[
                            f"{reg_node.name} - {local_node.name}"
                            for reg_node in st.session_state.central_node.get_regional_nodes()
                            for local_node in reg_node.get_local_nodes()
                        ]
                    )
                with col2:
                    st.write("")
                    st.write("")
                    if st.button(
                        "Go to interface",
                        type="primary",
                        width="stretch"
                    ):
                        st.session_state.selected_node = selected_node
                        st.rerun()

                setup_environment()

            with tab_notifications:
                show_notifications(st.session_state.central_node, is_central=True)

            with tab_pattern:
                st.header("Data patterns")
                if "context_features" not in st.session_state.central_node.state:
                    context_features = [
                        (
                            f"{col["name"]} -> {col['type']} "
                            f"({col['description']} {{{col['categories']}}})"
                            if col["type"] in ["Categorical", "Binary"]
                            else
                            f"{col["name"]} -> {col['type']} ({col['description']})"
                        )
                        for col in st.session_state.central_node.state["columns"]
                    ]
                    st.session_state.central_node.state["context_features"] = (
                        "; ".join(context_features)
                    )

                llm_col, divider , clustering_col = st.columns([10.9,0.2,10.9])
                with llm_col:
                    col1, col2 = st.columns([0.7, 0.3])
                    col1.markdown(
                        "#### Pattern Generated with LLM"
                    )
                    if col2.button(
                        "Generate extra patterns with LLM",
                        type="secondary",
                        width="stretch"
                    ):
                        generate_extra_patterns()
                    with st.container(border=True, height=400):
                        if "llm_patterns" not in st.session_state.central_node.state or \
                            len(st.session_state.central_node.state["llm_patterns"]["patterns"]) == 0:
                            st.info("No patterns generated with LLM yet.")
                        else:
                            sorted_items = sort_patterns_by_occurrence(
                                st.session_state.central_node.state["llm_patterns"]["patterns"]
                            )
                            for pattern in sorted_items:
                                with st.container(border=True):
                                    html_col, ignore_col, edit_col, send_col = st.columns([0.70, 0.1, 0.1, 0.1])
                                    with html_col:
                                        st.markdown(
                                            get_patterns_html(pattern, after_search=False),
                                            unsafe_allow_html=True
                                        )
                                    with ignore_col:
                                        if st.button(
                                            "❌",
                                            key=f"ignore_llm_pattern_{pattern["id"]}",
                                            type="secondary",
                                            width="stretch"
                                        ):
                                            _ignore_pattern_modal(pattern, pattern_mode="llm_patterns")
                                    with edit_col:
                                        if st.button(
                                            "✏️",
                                            key=f"edit_llm_pattern_{pattern["id"]}",
                                            type="secondary",
                                            width="stretch"
                                        ):
                                            _edit_pattern_modal(pattern, pattern["id"], pattern_mode="llm_patterns")
                                    with send_col:
                                        if st.button(
                                            "➤",
                                            key=f"send_llm_pattern_{pattern["id"]}",
                                            type="secondary",
                                            width="stretch"
                                        ):
                                            _show_pattern_sending_interface(st.session_state, pattern)
                with divider:
                    st.html(
                        '''
                            <div class="divider-vertical-line"></div>
                            <style>
                                .divider-vertical-line {
                                    border-left: 2px solid rgba(49, 51, 63, 0.2);
                                    height: 450px;
                                    margin: auto;
                                }
                            </style>
                        '''
                    )
                with clustering_col:
                    col1, col2 = st.columns([0.8, 0.2])
                    col1.markdown(
                        "#### Pattern obtained through Clustering"
                    )
                    if col2.button(
                        "Retrieve Clustering",
                        type="secondary",
                        width="stretch"
                    ):
                        st.session_state.undetected_pattern_dict = st.session_state.central_node.get_undetected_patterns_from_nodes()
                    with st.container(border=True, height=400):
                        if "undetected_pattern_dict" not in st.session_state or \
                             st.session_state.undetected_pattern_dict is None or \
                             st.session_state.undetected_pattern_dict == {}:
                            st.info("No patterns detected in local nodes yet.")
                        else:
                            for regional_node, local_nodes in st.session_state.undetected_pattern_dict.items():
                                for local_node, parent_patterns in local_nodes.items():
                                    with st.expander(f"{regional_node} - {local_node}", expanded=False):
                                        for i, (parent_pattern, patterns) in enumerate(parent_patterns.items()):
                                            for j, pattern in enumerate(patterns):
                                                with st.container(border=True):
                                                    html_col, frequency_col, ignore_col, send_col = st.columns([0.4, 0.4, 0.1, 0.1])
                                                    with html_col:
                                                        st.markdown(
                                                            _format_undecteted_pattern(pattern),
                                                            unsafe_allow_html=True
                                                        )
                                                    with frequency_col:
                                                        pattern["occurrence"] = st.selectbox(
                                                            "Occurrence",
                                                            ["FREQUENT", "INFREQUENT"],
                                                            key=f"occurrence_{regional_node}_{local_node}_{i}_{j}"
                                                        )
                                                    with ignore_col:
                                                        if st.button(
                                                            "❌",
                                                            key=f"ignore_undetected_{regional_node}_{local_node}_{i}_{j}",
                                                            type="secondary",
                                                            width="stretch"
                                                        ):
                                                            patterns.pop(j)
                                                            st.rerun()
                                                    with send_col:
                                                        if st.button(
                                                            "➤",
                                                            key=f"send_undetected_{regional_node}_{local_node}_{i}_{j}",
                                                            type="secondary",
                                                            width="stretch"
                                                        ):
                                                            _show_pattern_sending_interface(st.session_state, pattern)
                st.divider()
                st.markdown(
                    "#### Other Patterns"
                )
                with st.container(border=True, height=300):
                    if "patterns" not in st.session_state.central_node.state or \
                        len(st.session_state.central_node.state["patterns"]["patterns"]) == 0:
                        st.info("No other patterns added yet.")
                    else:
                        for pattern in st.session_state.central_node.state.get("patterns", {}).get("patterns", []):
                            with st.container(border=True):
                                    html_col, ignore_col, edit_col, send_col = st.columns([0.70, 0.1, 0.1, 0.1])
                                    with html_col:
                                        st.markdown(
                                            get_patterns_html(pattern, after_search=False),
                                            unsafe_allow_html=True
                                        )
                                    with ignore_col:
                                        if st.button(
                                            "❌",
                                            key=f"ignore_pattern_{pattern["id"]}",
                                            type="secondary",
                                            width="stretch"
                                        ):
                                            _ignore_pattern_modal(pattern)
                                    with edit_col:
                                        if st.button(
                                            "✏️",
                                            key=f"edit_pattern_{pattern["id"]}",
                                            type="secondary",
                                            width="stretch"
                                        ):
                                            _edit_pattern_modal(pattern, pattern["id"])
                                    with send_col:
                                        if st.button(
                                            "➤",
                                            key=f"send_pattern_{pattern["id"]}",
                                            type="secondary",
                                            width="stretch"
                                        ):
                                            _show_pattern_sending_interface(st.session_state, pattern)
                
                if st.button("Add Pattern", type="primary", width="stretch"):
                    if "patterns" not in st.session_state.central_node.state:
                        st.session_state.central_node.state["patterns"] = {"patterns": []}
                    _create_pattern_modal(
                        st.session_state.central_node.state["patterns"]["patterns"]
                    )

            with tab_report:
                col1, col2 = st.columns([0.9, 0.1])
                col1.header("Report")
                with col2:
                    report = st.session_state.final_report if \
                        "final_report" in st.session_state else None
                    st.write("")
                    # uploaded_file = st.file_uploader(
                    #     "Upload a report file",
                    #     type=["html"],
                    #     key="report_file_uploader"
                    # )
                    # if uploaded_file is not None and st.session_state.final_report is None:
                    #     report_content = uploaded_file.read().decode("utf-8")
                    #     st.session_state.final_report = report_content
                    #     print(st.session_state.final_report)
                    #     st.session_state.pending_toast.append(
                    #         {
                    #             "text": "Report imported successfully.",
                    #             "icon": "✅"
                    #         }
                    #     )
                    #     st.rerun()
                    if report is not None:
                        st.download_button(
                            label="Download Report",
                            data=report,
                            file_name=f"{st.session_state.central_node.state['dataset_name']}_report.html",
                            mime="text/html"
                        )

                if st.button("Generate Agent Report", type="primary", width="stretch"):
                    report = st.session_state.central_node.get_patterns_report()
                    pretty_report = _prettify_report(report)

                    st.session_state.pending_toast.append(
                        {
                            "text": "Agent report generation started. This may take a few moments.",
                            "icon": "⏳"
                        }
                    )
                    with st.spinner("Running agent to generate report..."):
                        agent = make_agent(
                            central_node=st.session_state.central_node,
                            pattern_report=pretty_report,
                            environment_structure=st.session_state.central_node.get_environment_structure(),
                            logger=st.session_state.central_node.state["general_logger"],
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
