"""
Module for displaying insights and monitoring information in the central node's UI.
"""
import streamlit as st
import streamlit.components.v1 as components
import math
import datetime as dt
import pandas as pd
import plotly.express as px
import plotly.io as pio
from typeguard import typechecked

@typechecked
def _get_average_samples_for_pattern(pattern_report: dict) -> int:
    """
    Receives a report with the pattern occurence amongst all nodes.
    Calculates the average number of samples that local nodes have for that pattern.

    Args:
        pattern_report (dict): A dictionary containing the pattern report for all nodes.
    Returns:
        int: The average number of samples for the pattern across all local nodes.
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

@typechecked
def _get_change_color(current: int | float, previous: int | float | None) -> str:
    """
    Returns CSS background color based on percentage change.

    Args:
        current (int | float): Current percentage value.
        previous (int | float | None): Previous percentage value.
    Returns:
        str: CSS color code representing the change.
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

@typechecked
def _show_pattern_report(node, final_report: dict, regions: dict) -> None:
    """
    Displays a table showing the occurrence of patterns over time for each local node.
    The table is structured with timestamps as columns and local nodes as rows.
    Differences between timestamps are highlighted with color coding to indicate
     increases or decreases in pattern occurrence.
    
    Args:
        node: The central node object.
        final_report (dict): A dictionary containing the pattern report over time.
        regions (dict): A dictionary with regional nodes as keys and their local nodes as values.
    """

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
    /* No default iframe margin, so nothing can show to the left of the frozen columns */
    html, body { margin: 0; padding: 0; }

    /* The wrapper is the ONLY scroll container (both directions), so the
       sticky header row and sticky node columns stay pinned to it */
    .rot-wrapper {
        width: 100%;
        max-height: 100vh;
        overflow: auto;
    }

    /* 'separate' instead of 'collapse': with collapsed borders, sticky cells
       leave their borders behind and data peeks through the gaps */
    .rot-wrapper table {
        border-collapse: separate; border-spacing: 0; width: 100%;
    }
    .rot-wrapper th, .rot-wrapper td {
        border-right: 1px solid #bdc3cc; border-bottom: 1px solid #bdc3cc;
        padding: 5px 9px;
        text-align: center; vertical-align: middle; white-space: nowrap;
    }
    .rot-wrapper thead tr:first-child th { border-top: 1px solid #bdc3cc; }
    .rot-wrapper .th-corner,
    .rot-wrapper .td-region { border-left: 1px solid #bdc3cc; }

    /* Header rows stay on top when scrolling down */
    .rot-wrapper thead {
        position: sticky;
        top: 0;
        z-index: 3;
    }
    .rot-wrapper .th-timestamp {
        background: #1a2233; color: #fff;
        font-size: 12px; font-weight: 600; letter-spacing: 0.04em;
    }
    .rot-wrapper .th-pattern {
        background: #2c3e6b; color: #e8edf5;
        font-weight: 600; font-size: 11px;
    }

    /* Top-left corner is frozen in both directions and sits above everything,
       so header cells slide underneath it instead of over the node columns */
    .rot-wrapper .th-corner {
        background: #f0f2f5;
        position: sticky;
        left: 0;
        z-index: 4;
    }

    /* Frozen node columns */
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
        /* Set by the script below to the real width of the region column */
        left: var(--local-left, 108px);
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
        <th class="th-corner" colspan="2" rowspan="2"></th>
    """

    for ts in timestamps:
        num_patterns = len(ts_pattern_keys[ts])
        html += f'<th class="th-timestamp" colspan="{num_patterns}">{ts}</th>'
    html += "</tr><tr>"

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
                                previous_pct = final_report[prev_ts].get(
                                    f"{region} - {node_key}", {}
                                ).get(pk, {}).get("percentage", 0.0)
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

    # Pin the local-node column exactly against the region column, whatever
    # width the region names make it (instead of a hardcoded 108px)
    html += """
    <script>
    (function () {
        function syncStickyOffsets() {
            var region = document.querySelector('.rot-wrapper .td-region');
            if (region) {
                document.documentElement.style.setProperty(
                    '--local-left', region.getBoundingClientRect().width + 'px'
                );
            }
        }
        syncStickyOffsets();
        window.addEventListener('resize', syncStickyOffsets);
    })();
    </script>
    """

    with st.expander("📋 Pattern Legend", expanded=False):
        st.markdown("'**-**' - This pattern has not yet been accepted by this node\n")
        for pk, label in pattern_number_map.items():
            st.markdown(f"{label}: {pk}")
    st.components.v1.html(html, height=400, scrolling=True)

@typechecked
def _show_statistics(node) -> None:
    """
    Display general statistics about the central node.
    Also allows the users to compare feature distributions across nodes.

    Args:
        node: The central node object.
    """

    col1, divider , col2 = st.columns([4.9,0.2,16.9])

    with col1:
        st.header("General Overview")

        general_data = {
            "Metric": [
                "Nº of Regional Nodes", "Nº of Local Nodes"
            ],
            "Value": [
                len(node.regional_nodes),
                sum(
                    len(reg_node.get_local_nodes())
                    for reg_node in node.get_regional_nodes()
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

        stats = node.get_stats_for_nodes()

        feature = st.selectbox(
            "Select a feature to view its statistics",
            options=[s["name"] for s in node.state["columns"]],
            key="selected_feature"
        )

        feature_info = next(
            (s for s in node.state["columns"] if s["name"] == feature),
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
                    bin_centers = [
                        (bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)
                    ]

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

@typechecked
def _show_pattern_report_graph_per_pattern(final_report: dict, regions: dict) -> None:
    """
    Displays line graphs (one per pattern) showing the percentage of samples with each 
    pattern over time for all nodes.

    Args:
        final_report (dict): A dictionary containing the pattern report over time.
        regions (dict): A dictionary with regional nodes as keys and their local nodes as values.
    """
    st.markdown("### Analysis of individual patterns over time")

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

@typechecked
def _render_scrollable_pies(
        figs: list,
        chart_size: int = 320,
        row_height: int = 420,
        bottom_gap: int = 24
    ) -> None:
    """
    Render a list of Plotly figures as a horizontally scrollable row
    with a fixed minimum size per chart.

    Args:
        figs (list): List of Plotly figures to render.
        chart_size (int): Width and height of each chart in pixels.
        row_height (int): Height of the scrollable row in pixels.
        bottom_gap (int): Additional space below the charts in pixels.
    """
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

@typechecked
def _show_pattern_report_graph_per_node(
    final_report: dict,
    regions: dict,
    unique_nodes: list
) -> None:
    """
    Displays pie charts for each local node, showing the distribution of patterns over time.

    Args:
        final_report (dict): A dictionary containing the pattern report over time.
        regions (dict): A dictionary with regional nodes as keys and their local nodes as values.
        unique_nodes (list): A list of unique local node identifiers in the format "RNX - LNY".
    """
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
                                        "Count": entry["count"] if isinstance(entry["count"], int) \
                                            else None,
                                        "Percentage": entry["percentage"] if \
                                            isinstance(entry["count"], int) else None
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

@st.dialog("Notify Local Nodes about Pattern Issues", width="large")
def _notify_local_nodes_dialog(node, state) -> None:
    """
    Dialog for notifying local nodes about pattern issues.
    Allows the user to select patterns and local nodes to send notifications.

    Args:
        node: The central node object.
    """
    st.markdown(
        "Select the patterns and local nodes you want to notify about missing patterns."
    )
    report = node.get_patterns_report()
    structure = node.get_environment_structure_dict()

    pattern_name = st.selectbox(
        "Select a pattern to notify about",
        options=list(report.keys()),
        key="pattern_to_notify"
    )

    pattern = next(
        ({"description": k, **v} for k, v in report.items() if k == pattern_name),
        None
    )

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
                key=f"present_noti_{regional_name}_{local_node}"
            )

            selected = c4.checkbox(
                "",
                key=f"select_noti_{regional_name}_{local_node}",
                disabled= not present
            )

            if selected:
                selected_nodes.append((regional_name, local_node))

    print(pattern_report)

    samples_goal = 0

    if selected_nodes:

        samples_goal = st.number_input(
            label="Enter the number of samples you want the selected local nodes to have after generation",
            help="Enter the number of samples you want the selected local nodes to have after generation",
            min_value=max(
                pattern_report["nodes"][regional_name][local_node]["count"]
                for regional_name, local_node in selected_nodes
            ),
            value=max(
                pattern_report["nodes"][regional_name][local_node]["count"]
                for regional_name, local_node in selected_nodes
            ),
            key="samples_goal"
        )

    st.divider()

    if st.button(
        f"Send to {len(selected_nodes)} selected nodes",
        type="primary",
        width="stretch",
        disabled=len(selected_nodes) == 0
    ):
        for regional_name, local_node in selected_nodes:
            notification = {
                "type": "MISSING_PATTERN",
                "origin_node": "Central node",
                "pattern": pattern,
                "occurrence": pattern["occurrence"],
                "num_samples": samples_goal - pattern_report["nodes"][regional_name][local_node]["count"],
                "message": (
                    f"Pattern - {pattern["description"]} - has less samples than expected. Do you want to generate samples "
                    f"to reach the desired number of samples? ({samples_goal})"
                ),
                "id": node.notification_count,
                "timestamp": dt.datetime.now(
                    dt.timezone.utc
                ).strftime("%Y-%m-%d %H:%M:%S")
            }

            node.notification_count += 1

            node.send_notification_to_node(
                regional_name,
                local_node,
                notification
            )

        st.session_state.pending_toast.append({
            "text": f"Notification sent to {len(selected_nodes)} nodes.",
            "icon": "✅"
        })

        st.rerun()

def show_insights_and_monitoring(node) -> None:
    """
    Display insights and monitoring information for the central node, 
    including pattern reports and statistics.

    Args:
        node: The central node object.
    """

    _show_statistics(node)

    st.header("Pattern Occurrence over time")

    if "report_over_time" not in node.state:
        node.state["report_over_time"] = []

    c1, c2 = st.columns([0.5, 0.5])

    if c1.button(
        "Add current report to history",
        type="secondary",
        width="stretch"
    ):
        current_report = node.get_patterns_report()
        record = {
            "timestamp": str(
                str(dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
            ),
            "report": current_report
        }
        node.state["report_over_time"].append(record)
        st.rerun()

    if len(node.state["report_over_time"])>0:
        col1, col2 = c2.columns([0.8,0.2])
        with col1:
            st.selectbox(
                "Select a report to remove from history",
                options=[
                    record['timestamp'] for record in node.state["report_over_time"]
                ],
                key="report_to_remove"
            )
        with col2:
            if st.button(
                "Remove selected report",
                type="secondary",
                width="stretch",
                disabled=len(node.state["report_over_time"]) == 0
            ):
                node.state["report_over_time"] = [
                    record for record in node.state["report_over_time"]
                    if record["timestamp"] != st.session_state.report_to_remove
                ]
                st.rerun()

    if len(node.state["report_over_time"]) != 0:
        unique_nodes = []
        final_report = {}
        regions = {}
        for record in node.state["report_over_time"]:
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
                                    "count": '-' if local_nodes[local_node] is None \
                                        else local_nodes[local_node]["count"],
                                    "percentage": '-' if local_nodes[local_node] is None \
                                        else local_nodes[local_node]["percentage"]
                                }
                            }
                        else:
                            (
                                final_report[timestamp][f"{regional_node} - {local_node}"]
                                [description]
                            ) = {
                                "occurrence": pattern_info["occurrence"],
                                "count": '-' if local_nodes[local_node] is None \
                                    else local_nodes[local_node]["count"],
                                "percentage": '-' if local_nodes[local_node] is None \
                                    else local_nodes[local_node]["percentage"]
                            }
        # ── Derive structure ──────────────────────────────────────────────────────

        _show_pattern_report(node, final_report, regions)

        _show_pattern_report_graph_per_pattern(final_report, regions)

        _show_pattern_report_graph_per_node(final_report, regions, unique_nodes)

        if st.button(
            "Notify local nodes about missing patterns",
            type="secondary",
            width="stretch",
            disabled= len(node.state.get("report_over_time", [])) == 0
        ):
            pattern_data = node.state["report_over_time"][-1]["report"]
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
                                    "id": node.notification_count
                                }
                                node.send_notification_to_node(
                                    regional_name=regional_node,
                                    local_name=local_node,
                                    notification=notification
                                )
                                node.notification_count += 1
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
        if st.button(
            "Send notifications to local node(s) about pattern(s)",
            type="secondary",
            width="stretch",
            disabled= len(node.state.get("report_over_time", [])) == 0
        ):
            _notify_local_nodes_dialog(node, node.state)
