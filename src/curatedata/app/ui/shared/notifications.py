"""
Module containing the visualisation for the notifications.
"""
import streamlit as st
import copy

from src.curatedata.app.helpers import missing_pattern_modal

def show_notifications(node, is_central=False):
    """
    Displays the notifications interface for the central node or local node.

    Args:
        node: The central node or local node object.
        is_central: A boolean indicating whether the node is a central node (True) \
                    or a local node (False).
    """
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
