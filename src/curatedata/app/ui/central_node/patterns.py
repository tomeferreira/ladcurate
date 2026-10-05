"""
Module forthe visualisation of data patterns in the central node of the application.
"""
import streamlit as st
import copy
import datetime as dt

from src.curatedata.app.core.central_node.data_patterns import generate_extra_patterns
from src.curatedata.app.components.patterns import get_patterns_html
from src.curatedata.utils.helpers import sort_patterns_by_occurrence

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

@st.dialog("Ignore Pattern", width='small')
def _ignore_pattern_modal(node, pattern, pattern_mode = "patterns"):
    st.warning(
        f"Are you sure you want to ignore the pattern ```{pattern['description']}```?\n"
        "This action cannot be undone."
    )
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Yes, ignore pattern", type="primary", width="stretch"):
            node.state[pattern_mode]["patterns"].remove(pattern)
            node.send_notification_to_all_nodes(
                {
                    "type": "PATTERN_REMOVED",
                    "pattern": pattern,
                    "timestamp": str(dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "message": 
                        f"Pattern '{pattern['description']}' has been removed by the central node.",
                    "id": node.notification_count
                }
            )
            node.notification_count += 1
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
def _edit_pattern_modal(node, pattern, p_id: int, pattern_mode = "patterns"):
    if "feature_info" not in st.session_state:
        st.session_state.feature_info = {
            col["name"]: {
                "type": col["type"],
                "description": col["description"],
                "categories": col["categories"] if col["type"] in ["Categorical", "Binary"] \
                              else None
            }
            for col in node.state["columns"]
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
                col["name"] for col in node.state["columns"]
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
            node.send_notification_to_all_nodes(
                {
                    "type": "PATTERN_EDIT",
                    "pattern": pattern,
                    "timestamp": str(dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                    "message": f"Pattern '{pattern['id']}' has been edited by the central node. "
                               f"New description: '{pattern['description']}'.",
                    "id": node.notification_count
                }
            )
            node.notification_count += 1
            for p in node.state[pattern_mode]["patterns"]:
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
def _create_pattern_modal(node, patterns):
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
            for col in node.state["columns"]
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
                col["name"] for col in node.state["columns"]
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

@st.dialog("Pattern Sending Interface", width="medium")
def _show_pattern_sending_interface(node, state, pattern):
    report = node.get_patterns_report()
    structure = node.get_environment_structure_dict()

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

def show_pattern_interface(node):
    """
    Displays the interface for managing data patterns in the central node. This includes:
    - Displaying patterns generated with LLM (Large Language Model).
    - Displaying patterns obtained through clustering from local nodes.
    - Displaying other patterns that have been manually added.

    Args:
        node: The central node object.
    """
    st.header("Data patterns")
    if "context_features" not in node.state:
        context_features = [
            (
                f"{col["name"]} -> {col['type']} "
                f"({col['description']} {{{col['categories']}}})"
                if col["type"] in ["Categorical", "Binary"]
                else
                f"{col["name"]} -> {col['type']} ({col['description']})"
            )
            for col in node.state["columns"]
        ]
        node.state["context_features"] = (
            "; ".join(context_features)
        )

    llm_col, divider , clustering_col = st.columns([10.9,0.2,10.9])
    with llm_col:
        col1, col2 = st.columns([0.7, 0.3])
        col1.markdown(
            "#### Pattern Generated with an LLM"
        )
        if col2.button(
            "Generate patterns with an LLM",
            type="secondary",
            width="stretch"
        ):
            generate_extra_patterns()
        with st.container(border=True, height=400):
            if "llm_patterns" not in node.state or \
                len(node.state["llm_patterns"]["patterns"]) == 0:
                st.info("No patterns generated with LLM yet.")
            else:
                sorted_items = sort_patterns_by_occurrence(
                    node.state["llm_patterns"]["patterns"]
                )
                for pattern in sorted_items:
                    with st.container(border=True):
                        st.markdown(f"**{pattern['description']}**")
                        html_col, ignore_col, edit_col, send_col = st.columns([0.70, 0.1, 0.1, 0.1])
                        with html_col:
                            st.markdown(
                                get_patterns_html(pattern, after_search=False),
                                unsafe_allow_html=True
                            )
                            st.markdown("")
                        with ignore_col:
                            if st.button(
                                "❌",
                                key=f"ignore_llm_pattern_{pattern["id"]}",
                                type="secondary",
                                width="stretch"
                            ):
                                _ignore_pattern_modal(
                                    node,
                                    pattern,
                                    pattern_mode="llm_patterns"
                                )
                        with edit_col:
                            if st.button(
                                "✏️",
                                key=f"edit_llm_pattern_{pattern["id"]}",
                                type="secondary",
                                width="stretch"
                            ):
                                _edit_pattern_modal(
                                    node,
                                    pattern,
                                    pattern["id"],
                                    pattern_mode="llm_patterns"
                                )
                        with send_col:
                            if st.button(
                                "➤",
                                key=f"send_llm_pattern_{pattern["id"]}",
                                type="secondary",
                                width="stretch"
                            ):
                                _show_pattern_sending_interface(
                                    node,
                                    st.session_state,
                                    pattern
                                )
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
            "#### Pattern obtained through clustering"
        )
        if col2.button(
            "Retrieve clustering information",
            type="secondary",
            width="stretch"
        ):
            st.session_state.undetected_pattern_dict = node.get_undetected_patterns_from_nodes()
        with st.container(border=True, height=400):
            if "undetected_pattern_dict" not in st.session_state or \
                    st.session_state.undetected_pattern_dict is None or \
                    st.session_state.undetected_pattern_dict == {}:
                st.info("No clusters detected in local nodes yet.")
            else:
                for regional_node, local_nodes in st.session_state.undetected_pattern_dict.items():
                    for local_node, parent_patterns in local_nodes.items():
                        with st.expander(f"{regional_node} - {local_node}", expanded=False):
                            for i, (_, patterns) in enumerate(parent_patterns.items()):
                                for j, pattern in enumerate(patterns):
                                    with st.container(border=True):
                                        (
                                            html_col, frequency_col,ignore_col, send_col
                                        ) = st.columns([0.4, 0.4, 0.1, 0.1])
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
                                                _show_pattern_sending_interface(
                                                    node,
                                                    st.session_state,
                                                    pattern
                                                )
    st.divider()
    st.markdown(
        "#### Other Patterns"
    )
    with st.container(border=True, height=300):
        if "patterns" not in node.state or \
            len(node.state["patterns"]["patterns"]) == 0:
            st.info("No other patterns added yet.")
        else:
            for pattern in node.state.get("patterns", {}).get("patterns", []):
                with st.container(border=True):
                    st.markdown(f"**{pattern['description']}**")
                    html_col, ignore_col, edit_col, send_col = st.columns([0.70, 0.1, 0.1, 0.1])
                    with html_col:
                        st.markdown(
                            get_patterns_html(pattern, after_search=False),
                            unsafe_allow_html=True
                        )
                        st.markdown("")
                    with ignore_col:
                        if st.button(
                            "❌",
                            key=f"ignore_pattern_{pattern["id"]}",
                            type="secondary",
                            width="stretch"
                        ):
                            _ignore_pattern_modal(node, pattern)
                    with edit_col:
                        if st.button(
                            "✏️",
                            key=f"edit_pattern_{pattern["id"]}",
                            type="secondary",
                            width="stretch"
                        ):
                            _edit_pattern_modal(node, pattern, pattern["id"])
                    with send_col:
                        if st.button(
                            "➤",
                            key=f"send_pattern_{pattern["id"]}",
                            type="secondary",
                            width="stretch"
                        ):
                            _show_pattern_sending_interface(node, st.session_state, pattern)

    if st.button("Add Pattern", type="primary", width="stretch"):
        if "patterns" not in node.state:
            node.state["patterns"] = {"patterns": []}
        _create_pattern_modal(
            node,
            node.state["patterns"]["patterns"]
        )
