import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.experimental import enable_iterative_imputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from xgboost import XGBClassifier
from ucimlrepo import fetch_ucirepo

# from src.curatedata.GAIN-master.gain import gain
from .visualisation.plot import pareto_curve, performance_comparison
from .utils.preprocessing import one_hot_encode, normalize, apply_original_types
from .utils.amputate import multivariate_amputate_data
from .utils.evaluate import evaluate
from .data_issues.missing_data.imputation_evaluation import evaluate_imputation_quality_for_all

N_JOBS = 10

# Change to other file
def _load_dataset():
    ionosphere = fetch_ucirepo(id=52)
  
    x = ionosphere.data.features
    x = one_hot_encode(x)
    y = ionosphere.data.targets.to_numpy()[:,0]
    le = LabelEncoder()
    le.fit(y)
    y = le.transform(y)

    return x, y

def split_data(x: pd.DataFrame, y, train_index: list, test_index: list) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x_train_split = x.iloc[train_index]
    y_train_split = pd.Series(y[train_index], index=x_train_split.index)
    x_test_split = x.iloc[test_index]
    y_test_split  = pd.Series(y[test_index],  index=x_test_split.index)

    return x_train_split, x_test_split, y_train_split, y_test_split

def impute_missing_values(x_train_split: pd.DataFrame, x_test_split: pd.DataFrame, y_train_split: pd.Series, y_test_split: pd.Series) -> dict:
    imputers = {
        "MICE": IterativeImputer(),
        # "GAIN": gain(),
        "missForest": IterativeImputer(estimator=RandomForestRegressor(n_jobs=N_JOBS)),
        "kNN": KNNImputer(n_neighbors=5),
        "SimpleImputation": SimpleImputer(strategy='mean'),
        # "Deletion": None
    }

    data = {}

    for name, imputer in imputers.items():
        if imputer is not None:
            imputer.fit(x_train_split)
            x_train_split_imputed = pd.DataFrame(imputer.transform(x_train_split), columns=x_train_split.columns)
            x_test_split_imputed = pd.DataFrame(imputer.transform(x_test_split), columns=x_test_split.columns)

            x_train_split_imputed = apply_original_types(x_train_split_imputed, x_train_split)
            x_test_split_imputed = apply_original_types(x_test_split_imputed, x_test_split)

            data[name] = (x_train_split_imputed, x_test_split_imputed, y_train_split, y_test_split)
        else:
            x_train_split = x_train_split.dropna()
            y_train_split = y_train_split[x_train_split.index]
            x_test_split = x_test_split.dropna()
            y_test_split = y_test_split[x_test_split.index]
            data[name] = (x_train_split, x_test_split, y_train_split, y_test_split)

    return data

def run():

    x, y = _load_dataset()

    skf = StratifiedKFold(n_splits=5)

    scores_list = {}

    for i, (train_index, test_index) in enumerate(skf.split(x, y)):

        x_train_split, x_test_split, y_train_split, y_test_split = split_data(x, y, train_index, test_index)

        # for i in range(30):

        x_train_split_amputated, y_train_split = multivariate_amputate_data(x_train_split, y_train_split, method="MCAR", missing_rate=20)
        x_test_split_amputated, y_test_split = multivariate_amputate_data(x_test_split, y_test_split, method="MCAR", missing_rate=20)

        x_train_split_normalized, x_test_split_normalized = normalize(x_train_split_amputated, x_test_split_amputated)

        x_train_split_normalized = apply_original_types(x_train_split_normalized, x_train_split)
        x_test_split_normalized = apply_original_types(x_test_split_normalized, x_test_split)

        data = impute_missing_values(x_train_split_amputated, x_test_split_amputated, y_train_split, y_test_split)

        for imputer_name, (x_train_split_imputed, x_test_split_imputed, y_train_split, y_test_split) in data.items():
            print(f"Imputer: {imputer_name}")
            scores = evaluate(
                classifiers={
                    "XGBoost": XGBClassifier(n_jobs=N_JOBS),
                    "Random Forest": RandomForestClassifier(n_jobs=N_JOBS),
                    "SVC": SVC(max_iter=100000000,probability=True),
                    "Logistic Regression": LogisticRegression(),
                    "kNN": KNeighborsClassifier(n_jobs=N_JOBS)
                },
                x_train=x_train_split_imputed,
                x_test=x_test_split_imputed,
                y_train=y_train_split,
                y_test=y_test_split
            )
            print(f"Scores: {scores}")
            if imputer_name not in scores_list:
                scores_list[imputer_name] = []
            scores_list[imputer_name].append(scores)
        
    mae_scores = evaluate_imputation_quality_for_all({k: x_test for k, (x_train, x_test, y_train, y_test) in data.items() if k != "Deletion"}, x_test_split)

    pareto_curve(mae_scores, "Imputation Method", "MAE Score")

    avg_scores = {}
    for imputer_name, scores in scores_list.items():  
        avg_scores[imputer_name] = {name: sum(score[name] for score in scores) / len(scores) for name in scores[0].keys()}

    print("\nAverage Scores:")
    for imputer_name, scores in avg_scores.items():
        print(f"Imputer: {imputer_name}")
        print(f"Scores: {scores}")

    mean_scores_per_imputer = {}

    for imputer_name, scores in avg_scores.items():
        mean_score = sum(scores.values()) / len(scores)
        mean_scores_per_imputer[imputer_name] = mean_score
    
    performance_comparison(mean_scores_per_imputer, "Imputation Method", "Average Accuracy Score")

    return

if __name__=='__main__':
    run()