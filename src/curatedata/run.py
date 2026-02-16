import pandas as pd
import os
import json
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

# from src.curatedata.GAIN-master.gain import gain
from src.curatedata.dataset_documentation.data_card import DataCard
from .visualisation.plot import pareto_curve, performance_comparison
from .utils.preprocessing import normalize, apply_original_types
from .utils.missing_data_generation import multivariate_md_generation
from .utils.evaluate import evaluate
from .utils.load_data import load_dataset
from .data_issues.missing_data.imputation_evaluation import evaluate_imputation_quality_for_all
from .data_issues.missing_data.imputation import impute_missing_values

N_JOBS = 10

def split_data(x: pd.DataFrame, y, train_index: list, test_index: list) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x_train = x.iloc[train_index]
    y_train = pd.Series(y[train_index], index=x_train.index)
    x_test = x.iloc[test_index]
    y_test  = pd.Series(y[test_index],  index=x_test.index)

    return x_train, x_test, y_train, y_test

def run():

    for dataset in os.listdir("datasets"):

        dataset_name = dataset.split(".")[0]

        card = DataCard(dataset_name,save_path="output")

        print(f"\n\nDataset: {dataset}")

        x, y = load_dataset("datasets/" + dataset)

        df = x.copy()
        df["target"] = y

        card.update_overview(df, target="target")

        skf = StratifiedKFold(n_splits=5)

        scores_list = {}

        for i, (train_index, test_index) in enumerate(skf.split(x, y)):

            x_train, x_test, y_train, y_test = split_data(x, y, train_index, test_index)

            # for i in range(30):

            x_train_missing, y_train = multivariate_md_generation(x_train, y_train, method="MCAR", missing_rate=20)
            x_test_missing, y_test = multivariate_md_generation(x_test, y_test, method="MCAR", missing_rate=20)

            x_train_normalized, x_test_normalized = normalize(x_train_missing, x_test_missing)

            x_train_normalized = apply_original_types(x_train_normalized, x_train)
            x_test_normalized = apply_original_types(x_test_normalized, x_test)

            data = impute_missing_values(imputers = {
                                                    "MICE": IterativeImputer(),
                                                    # "GAIN": gain(),
                                                    "missForest": IterativeImputer(estimator=RandomForestRegressor(n_jobs=N_JOBS)),
                                                    "kNN": KNNImputer(n_neighbors=5),
                                                    "SimpleImputation": SimpleImputer(strategy="mean"),
                                                    # "Deletion": None
                                                },
                                                x_train = x_train_missing,
                                                x_test = x_test_missing,
                                                y_train = y_train,
                                                y_test = y_test)

            for imputer_name, (x_train_imputed, x_test_imputed, y_train, y_test) in data.items():
                print(f"Imputer: {imputer_name}")
                scores = evaluate(
                    classifiers={
                        "XGBoost": XGBClassifier(n_jobs=N_JOBS),
                        "Random Forest": RandomForestClassifier(n_jobs=N_JOBS),
                        "SVC": SVC(max_iter=100000000,probability=True),
                        "Logistic Regression": LogisticRegression(),
                        "kNN": KNeighborsClassifier(n_jobs=N_JOBS)
                    },
                    x_train=x_train_imputed,
                    x_test=x_test_imputed,
                    y_train=y_train,
                    y_test=y_test
                )
                print(f"Scores: {scores}")
                if imputer_name not in scores_list:
                    scores_list[imputer_name] = []
                scores_list[imputer_name].append(scores)

        mae_scores = evaluate_imputation_quality_for_all({k: x_test for k, (x_train, x_test, y_train, y_test) in data.items() if k != "Deletion"}, x_test)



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

        # Save related data and plots to use in data card

        performance_comparison(mean_scores_per_imputer, "Imputation Method", "Average F1 Score", save_path=f"output/{dataset_name}_performance_comparison.png")

        pareto_curve(mae_scores, "Imputation Method", "MAE Score", save_path=f"output/{dataset_name}_pareto_curve.png")

        file_to_save = {
            "dataset": dataset,
            "imputers": list(scores_list.keys()),
            "classifiers": list(scores_list[scores_list.keys().__iter__().__next__()][0].keys()),
            "best_imputer": max(mean_scores_per_imputer, key=mean_scores_per_imputer.get),
            "avg_scores": avg_scores,
            "mean_scores_per_imputer": mean_scores_per_imputer,
            "mae_scores": mae_scores
        }

        json.dump(file_to_save, open(f"output/{dataset_name}_results.json", "w", encoding="utf-8"), indent=4)

        card.update_missing_data(
            results_path=f"output/{dataset_name}_results.json",
            pareto_path=f"{dataset_name}_pareto_curve.png",
            performance_path=f"{dataset_name}_performance_comparison.png"
        )

        card.render()

    return

if __name__=="__main__":
    run()
