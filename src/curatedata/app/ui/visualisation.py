import streamlit as st

from components.comment_save_modal import comment_and_save_modal
from core.visualisation import (
    create_scatter,
    create_histogram,
    create_box,
    create_bar
)

from src.curatedata.utils.helpers import get_numeric_features, get_categorical_features

def show_visualisation():
    st.title("Visualisation")
    st.markdown("### Custom Visualisation")

    numeric_cols = get_numeric_features(st.session_state.current_df)
    categorical_cols = get_categorical_features(st.session_state.current_df)

    plot_type = st.selectbox("Plot Type", ["Scatter Plot", "Histogram", "Box Plot", "Bar Chart"])

    fig = None

    if plot_type == "Scatter Plot":
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", numeric_cols, index=0)
        y = c2.selectbox("Y", numeric_cols, index=min(1, len(numeric_cols) - 1))
        color = c3.selectbox("Color by", ["None"] + categorical_cols)
        fig = create_scatter(
            st.session_state.current_df,
            x,
            y,
            color if color != "None" else None
        )

    elif plot_type == "Histogram":
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", numeric_cols)
        color = c2.selectbox("Color by", ["None"] + categorical_cols)
        fig = create_histogram(
            st.session_state.current_df,
            col,
            color if color != "None" else None
        )

    elif plot_type == "Box Plot":
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", numeric_cols)
        group = c2.selectbox("Group by", ["None"] + categorical_cols)
        fig = create_box(
            st.session_state.current_df,
            col,
            group if group != "None" else None
        )

    elif plot_type == "Bar Chart":
        if not categorical_cols:
            st.warning("No categorical columns available for Bar Chart.")
            return
        col = st.selectbox("Column", categorical_cols)
        fig = create_bar(st.session_state.current_df, col)

    if fig:
        st.plotly_chart(fig, width="stretch")

        if st.button("Comment and Save", width="stretch"):
            comment_and_save_modal()
