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

from src.curatedata.data_issues.missing_data.imputation_techniques.wrappers import GAINImputer
from src.curatedata.dataset_documentation.data_card import DataCard
from src.curatedata.visualisation.plot import pareto_curve, performance_comparison
from src.curatedata.utils.preprocessing import normalize, apply_original_types
from src.curatedata.utils.missing_data_generation import multivariate_md_generation
from src.curatedata.utils.evaluate import evaluate_classification
from src.curatedata.utils.load_data import load_dataset
from src.curatedata.data_issues.missing_data.imputation_evaluation import evaluate_imputation_quality_for_all
from src.curatedata.data_issues.missing_data.imputation import impute_missing_values

N_JOBS = 10

def split_data(x: pd.DataFrame, y, train_index: list, test_index: list) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x_train = x.iloc[train_index]
    y_train = pd.Series(y[train_index], index=x_train.index)
    x_test = x.iloc[test_index]
    y_test  = pd.Series(y[test_index],  index=x_test.index)

    return x_train, x_test, y_train, y_test

def test_run():

    for dataset in os.listdir("datasets"):

        dataset_name = dataset.split(".")[0]

        if dataset_name in ["liver"]:
            continue

        card = DataCard(dataset_name,save_path="output")

        print(f"\n\nDataset: {dataset}")

        x, y = load_dataset("datasets/" + dataset)

        x_missing, y_missing = multivariate_md_generation(x, y, method="MCAR", missing_rate=7)

        x_norm, x_original_norm = normalize(x_missing, x)

        x_preproc = apply_original_types(x_norm, x)
        y_preproc = y_missing

        df = x_preproc.copy()
        df["target"] = y_preproc

        card.update_overview(df, target="target")

        skf = StratifiedKFold(n_splits=5)

        scores_list = {}

        for _, (train_index, test_index) in enumerate(skf.split(x_preproc, y_preproc)):

            _, x_test_original, _, _ = split_data(x_original_norm, y, train_index, test_index)

            x_train, x_test, y_train, y_test = split_data(x_preproc, y_preproc, train_index, test_index)

            data = impute_missing_values(imputers = {
                                                    "MICE": IterativeImputer(),
                                                    # "GAIN": GAINImputer(batch_size=32, iterations=100),
                                                    "missForest": IterativeImputer(estimator=RandomForestRegressor(n_jobs=N_JOBS)),
                                                    "kNN": KNNImputer(n_neighbors=5),
                                                    "SimpleImputation": SimpleImputer(strategy="mean"),
                                                    "Deletion": None
                                                },
                                                x_train = x_train,
                                                x_test = x_test,
                                                y_train = y_train,
                                                y_test = y_test)

            for imputer_name, (x_train_imputed, x_test_imputed, y_train_impute, y_test_impute) in data.items():
                print(f"Imputer: {imputer_name}")
                print(x_test_imputed)
                print(y_test_impute)
                scores = evaluate_classification(
                    classifiers={
                        "XGBoost": XGBClassifier(n_jobs=N_JOBS),
                        "Random Forest": RandomForestClassifier(n_jobs=N_JOBS),
                        "SVC": SVC(max_iter=100000000,probability=True),
                        "Logistic Regression": LogisticRegression(),
                        "kNN": KNeighborsClassifier(n_jobs=N_JOBS)
                    },
                    x_train=x_train_imputed,
                    x_test=x_test_imputed,
                    y_train=y_train_impute,
                    y_test=y_test_impute
                )
                print(f"Scores: {scores}")
                if imputer_name not in scores_list:
                    scores_list[imputer_name] = []
                scores_list[imputer_name].append(scores)

        mae_scores = evaluate_imputation_quality_for_all({k: x_test_eval for k, (x_train_eval, x_test_eval, y_train_eval, y_test_eval) in data.items() if k != "Deletion"}, x_test_original)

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

        fig = performance_comparison(mean_scores_per_imputer, "Imputation Method", "Average F1 Score")
        fig.savefig(f"output/{dataset_name}_performance_comparison.png")

        fig = pareto_curve(mae_scores, "Imputation Method", "MAE Score")
        fig.savefig(f"output/{dataset_name}_pareto_curve.png")

        file_to_save = {
            "dataset": dataset,
            "imputers": list(scores_list.keys()),
            "classifiers": list(scores_list[scores_list.keys().__iter__().__next__()][0].keys()),
            "best_imputer": max(mean_scores_per_imputer, key=mean_scores_per_imputer.get),
            "avg_scores": avg_scores,
            "mean_scores_per_imputer": mean_scores_per_imputer,
            "mae_scores": mae_scores
        }

        with open(f"output/{dataset_name}_results.json", "w", encoding="utf-8") as f:
            json.dump(file_to_save, f, indent=4)

        card.update_missing_data(
            results_path=f"output/{dataset_name}_results.json",
            pareto_path=f"{dataset_name}_pareto_curve.png",
            performance_path=f"{dataset_name}_performance_comparison.png"
        )

        card.render()

    return

if __name__=="__main__":
    test_run()
