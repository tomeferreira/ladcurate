from src.curatedata.dataset_documentation.data_card import DataCard
from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()
iris_df = pd.DataFrame(data=iris.data,
						columns=iris.feature_names)
iris_df['target'] = iris.target

data_card = DataCard("test")

data_card.update_overview(iris_df,'target')