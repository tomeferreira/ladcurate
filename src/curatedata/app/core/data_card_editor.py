import streamlit as st


def get_dataset_snapshot(state):
	desc = state.report.get_description().table
	variables_desc = state.report.get_description().variables
	return {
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
	}
