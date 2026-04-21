import streamlit as st


def get_dataset_snapshot(state):
    desc = state.report.table
    variables_desc = state.report.variables
    return {
        "size_of_dataset": f"{desc["memory_size"]} Bytes",
        "number_of_rows": str(desc["n"]),
        "number_of_features": str(desc["n_var"]),
        "number_of_classes": 
            str(variables_desc[st.session_state.df.columns[-1]]["n_distinct"]) \
            if variables_desc[st.session_state.df.columns[-1]]["type"] in ["Categorical", "Binary"]\
            else "N/A",
        "missing_values_count": str(desc["n_cells_missing"]),
        "missing_values_percentage": str(round(desc["p_cells_missing"] * 100, 3)),
        "duplicate_rows_count": str(desc["n_duplicates"]),
        "duplicate_rows_percentage": str(round(desc["p_duplicates"], 3)),
        "caption": state.card_json["dataset_overview"]["dataset_snapshot"]["caption"],
        "notes": state.card_json["dataset_overview"]["dataset_snapshot"]["notes"]
    }

def get_description_statistics(state):
    desc = state.report.table
    variables_desc = state.report.variables
    return {
            feature: {
                "count":
                    str(desc["n"] - stats["n_missing"]),
                "mean":
                    str(round(stats["mean"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "std":
                    str(round(stats["std"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "min":
                    str(round(stats["min"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "25%":
                    str(round(stats["25%"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "50%":
                    str(round(stats["50%"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "75%":
                    str(round(stats["75%"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "max":
                    str(round(stats["max"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "mode": 
                    str(stats["value_counts_without_nan"].idxmax()) if stats["type"].lower() in ["categorical", "binary"] \
                    else "N/A",
            }
            for feature, stats in variables_desc.items()
    }

def get_data_fields(state):
    return [
        {
            "field_name": feature,
            "field_type": vals.get("type", ""),
            "field_description": (
                vals.get("description", "") + \
                (f" Categories: {vals.get('categories', '')}" if vals.get("categories") else "")
            ),
        }
        for feature, vals in state.columns.items()
    ]
