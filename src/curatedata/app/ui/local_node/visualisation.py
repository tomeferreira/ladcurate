"""
Module for visualisation of the dataset in the local node.
"""
import streamlit as st
import logging

from src.curatedata.app.core.local_node.visualisation import (
    create_scatter,
    create_histogram,
    create_box,
    create_bar,
    create_violin,
    create_kde,
    create_lower_dimension_plot
)

from src.curatedata.utils.helpers import get_numeric_features, get_categorical_features

log = logging.getLogger("streamlit_app")

def show_visualisation(state):
    """
    Displays the visualisation interface for the dataset in the local node.

    Args:
        state: The current state of the local node.
    """
    st.title("Visualisation")
    st.markdown("### Custom Visualisation")

    numeric_cols = get_numeric_features(
        state["dataset"],
        dtype=state["columns"]
    )
    categorical_cols = get_categorical_features(
        state["dataset"],
        dtype=state["columns"]
    )

    plot_type = st.selectbox(
        "Plot Type",
        [
            "Scatter Plot", "Histogram", "Box Plot", "Bar Chart",
            "Violin Plot", "KDE Plot", "Dimensionality Reduction"
        ]
    )

    fig = None

    if plot_type == "Scatter Plot":
        log.info("[Visualisation] User selected Scatter Plot")
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", numeric_cols, index=0)
        y = c2.selectbox("Y", numeric_cols, index=min(1, len(numeric_cols) - 1))
        color = c3.selectbox("Color by", ["None"] + categorical_cols)
        fig = create_scatter(
            state["dataset"],
            x,
            y,
            color if color != "None" else None
        )

    elif plot_type == "Histogram":
        log.info("[Visualisation] User selected Histogram Plot")
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", numeric_cols)
        color = c2.selectbox("Color by", ["None"] + categorical_cols)
        fig = create_histogram(
            state["dataset"],
            col,
            color if color != "None" else None
        )

    elif plot_type == "Box Plot":
        log.info("[Visualisation] User selected Box Plot Plot")
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", numeric_cols)
        group = c2.selectbox("Group by", ["None"] + categorical_cols)
        fig = create_box(
            state["dataset"],
            col,
            group if group != "None" else None
        )

    elif plot_type == "Bar Chart":
        log.info("[Visualisation] User selected Bar Chart Plot")
        if not categorical_cols:
            st.warning("No categorical columns available for Bar Chart.")
            return
        col = st.selectbox("Column", categorical_cols)
        fig = create_bar(state["dataset"], col)

    elif plot_type == "Violin Plot":
        log.info("[Visualisation] User selected Violin Plot")
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", categorical_cols, index=0)
        y = c2.selectbox("Y", numeric_cols, index=0)
        color = c3.selectbox("Color by", ["None"] + categorical_cols)
        fig = create_violin(
            state["dataset"],
            x,
            y,
            color if color != "None" else None
        )
    elif plot_type == "KDE Plot":
        log.info("[Visualisation] User selected KDE Plot")
        col = st.selectbox("Column", numeric_cols)
        fig = create_kde(state["dataset"], col)
    elif plot_type == "Dimensionality Reduction":
        log.info("[Visualisation] User selected Dimensionality Reduction Plot")
        col1, col2 = st.columns(2)
        mode = col1.selectbox("Method", ["PCA", "t-SNE"])
        color_col = col2.selectbox("Color by", ["None"] + categorical_cols)
        fig = create_lower_dimension_plot(
            df=state["dataset"],
            mode=mode,
            color_col=color_col if color_col != "None" else None
        )

    if fig:
        st.plotly_chart(fig, width="stretch")
