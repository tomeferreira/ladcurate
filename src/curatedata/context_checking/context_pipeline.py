import pandas as pd


from .prompt_context import get_context_patterns
from .search_patterns import search_patterns_in_dataset
from .compare_patterns import compare_patterns


def check_context(df: pd.DataFrame):
	### NOT COMPLETE ###
	pattern_dict_list = get_context_patterns()

	if len(pattern_dict_list) == 0:
		raise ValueError("No patterns found.")
	
	n_responses = len(pattern_dict_list)
	if n_responses == 1:
		search_results = search_patterns_in_dataset(pattern_dict_list[0]["patterns"], df)
	else:
		for i in range(len(pattern_dict_list)):
			for j in range(i+1, len(pattern_dict_list)):
				for k in range(len(pattern_dict_list[i])):
					for l in range(len(pattern_dict_list[j])):
						similarity = compare_patterns(pattern_dict_list[i]["patterns"][k], pattern_dict_list[j]["patterns"][l])
						print(f"Similarity between pattern {i} and pattern {j}: {similarity}")
		###### TEMP ######
		search_results = search_patterns_in_dataset(pattern_dict_list[0]["patterns"], df)
		##################

	return search_results


if __name__ == "__main__":
	df = pd.read_csv("datasets/bccoimbra.csv")
	print(check_context(df))
