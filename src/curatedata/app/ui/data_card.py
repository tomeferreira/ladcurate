import streamlit as st
import streamlit.components.v1 as components

def show_data_card():
    """
    Will get redone from 0
    """
    st.title("Data Card")
    ### UPDATES ###

    # Load information
    desc = st.session_state.report.get_description().table
    variables_desc = st.session_state.report.get_description().variables

    # Summary
    st.session_state.card.update_summary({
                    "dataset_name": st.session_state.dataset_name,
                    "summary": st.session_state.dataset_description
                })
    
    # Authorship
    st.session_state.card.update_authorship({})

    # Dataset overview
    st.session_state.card.update_dataset_overview({
        "dataset_snapshot": {
            "size_of_dataset": f"{desc["memory_size"]} Bytes",
            "number_of_rows": str(desc["n"]),
            "number_of_features": str(desc["n_var"]),
            "number_of_classes": str(variables_desc[st.session_state.df.columns[-1]]["n_distinct"]) \
                                     if variables_desc[st.session_state.df.columns[-1]]["type"] in ["Categorical", "Binary"] \
                                     else "N/A",
            "missing_values_count": str(desc["n_cells_missing"]),
            "missing_values_percentage": str(round(desc["p_cells_missing"] * 100, 3)),
            "duplicate_rows_count": str(desc["n_duplicates"]),
            "duplicate_rows_percentage": str(round(desc["p_duplicates"], 3)),
        },
        "descriptive_statistics": {
            "features": {
                feature: {
                    "count": desc["n"] - stats["n_missing"],
                    "mean": round(stats["mean"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "std": round(stats["std"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "min": round(stats["min"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "25%": round(stats["25%"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "50%": round(stats["50%"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "75%": round(stats["75%"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "max": round(stats["max"], 3) if stats["type"].lower() == "numeric" else "N/A",
                    "mode": stats["value_counts_without_nan"].idxmax() if stats["type"].lower() in ["categorical", "binary"] else "N/A",
                }
                for feature, stats in variables_desc.items()
            }
        }
    })

    # 

    ### RENDERS ###
    st.session_state.card.render()
    rendered = st.session_state.card.compile_card()

    st.markdown("""
        <style>
            iframe {
                border-top: 2px solid #e0e0e0 !important;
                width: 100% !important;
            }
        </style>
    """, unsafe_allow_html=True)

    st.download_button(
        label="⬇ Export HTML",
        data=rendered,
        file_name=f"data_card_{st.session_state.dataset_name}.html",
        mime="text/html"
    )

    components.html(rendered, height=800, scrolling=True)
