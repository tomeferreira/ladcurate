import pandas as pd
from sklearn.model_selection import StratifiedKFold 
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import IterativeImputer
from mdatagen.univariate.uMAR import uMAR
from ucimlrepo import fetch_ucirepo 


def load_dataset():
	ionosphere = fetch_ucirepo(id=52)
	
	# data (as pandas dataframes) 
	x = ionosphere.data.features
	y = ionosphere.data.targets.to_numpy()[:,0]
	le = LabelEncoder()
	le.fit(y)
	y = le.transform(y)

	return x, y

def main():
	"""
	
	"""

	x, y = load_dataset()

	skf = StratifiedKFold(n_splits=5)

	generator = uMAR(X=x,
					y=y,
					missing_rate=25,
					x_miss='Attribute1',
					x_obs='Attribute4')
	
	generated_data = generator.lowest()

	x = generated_data[x.columns()]
	y = generated_data[generated_data.columns()[len(generated_data.columns())-1]]

	for i, (train_index, test_index) in enumerate(skf.split(x, x['Attribute1'])):

		print(f"Fold {i}:")

		x_train_split = x.iloc[train_index]
		print(f"Train X shape: {x_train_split.shape}")
		y_train_split = y[train_index]
		print(f"Train Y shape: {y_train_split.shape}")
		x_test_split = x.iloc[test_index]
		print(f"Test X shape: {x_test_split.shape}")
		y_test_split = y[test_index]
		print(f"Test Y shape: {y_test_split.shape}")

		imp_mean = IterativeImputer()
		imp_mean.fit(x_train_split)
		x_train_split_imputed = imp_mean.transform(x_train_split)
		x_test_split_imputed = imp_mean.transform(x_test_split)

		print(x_train_split_imputed)
		print(x_train_split)
	

	return

if __name__=='__main__':
	main()