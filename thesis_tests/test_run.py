import pandas as pd
import numpy as np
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

from src.curatedata.data_issues.missing_data.imputation_techniques.gain_wrapper import WrapperGAIN
from src.curatedata.visualisation.plot import pareto_curve, performance_comparison
from src.curatedata.utils.preprocessing import normalize, preprocess_data, one_hot_encode, apply_types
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

        print(f"Running dataset: {dataset_name}")

        df_general = load_dataset("datasets/" + dataset)

        x, y = preprocess_data(df_general)
        # Needed to calculate MAE scores for imputation evaluation, since after one-hot encoding the original values are not directly comparable with the imputed ones
        x_original_encoded, encoded_columns = one_hot_encode(x, x)
        dtypes_to_cast = {col: "Float64" if col not in encoded_columns else "Int64" for col in x_original_encoded.columns}

        ### Impute missing values ###

        x_missing = multivariate_md_generation(x, y, method="MCAR", missing_rate=21)

        ### One-hot encode data ###

        x_encoded, encoded_columns = one_hot_encode(x_missing, x)
        

        ### Stratified K-Fold Cross Validation ###

        skf = StratifiedKFold(n_splits=5)

        scores_list = {}
        mean_error_scores = {}

        for _, (train_index, test_index) in enumerate(skf.split(x_encoded, y)):
            _, x_test_original, _, _ = split_data(x_original_encoded, y, train_index, test_index)

            x_train, x_test, y_train, y_test = split_data(x_encoded, y, train_index, test_index)

            x_train = x_train.reset_index(drop=True)
            x_test = x_test.reset_index(drop=True)
            y_train = y_train.reset_index(drop=True)
            y_test = y_test.reset_index(drop=True)

            ### Normalize data ###

            x_train_normalized, scaler, _ = normalize(x_train)

            x_test_normalized = scaler.transform(x_test)
            x_test_normalized = pd.DataFrame(x_test_normalized, columns=x_test.columns)
            x_test_original_normalized = scaler.transform(x_test_original)
            x_test_original_normalized = pd.DataFrame(x_test_original_normalized, columns=x_test_original.columns)

            ### Impute missing values ###

            data = impute_missing_values(imputers = {
                                                    "MICE": IterativeImputer(),
                                                    "GAIN": WrapperGAIN(),
                                                    "missForest": IterativeImputer(estimator=RandomForestRegressor(n_jobs=N_JOBS)),
                                                    "kNN": KNNImputer(),
                                                    "Mean Imputation": SimpleImputer(strategy="mean"),
                                                    "Deletion": None
                                                },
                                                x_train = x_train_normalized,
                                                x_test = x_test_normalized,
                                                y_train = y_train,
                                                y_test = y_test)

            for imputer_name, (x_train_imputed, x_test_imputed, y_train_impute, y_test_impute) in data.items():
                x_train_imputed = apply_types(x_train_imputed, dtypes_to_cast)
                x_test_imputed = apply_types(x_test_imputed, dtypes_to_cast)

                ### Evaluate classification performance ###

                # Change column names so there is no problem with XGBoost and [ characters in column names
                columns = []
                for i,col in enumerate(x_train_imputed.columns):
                    if x_train_imputed[col].dtype == "object" or (x_train_imputed[col].dtype.name in ["int",np.integer] and len(x_train_imputed[col].unique()) <= 5):
                        columns.append("cat_" + str(i))
                    else:
                        columns.append("cont_"+ str(i))
                x_train_imputed.columns = columns
                x_test_imputed.columns = columns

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

            ### Evaluate imputation quality ###

            mae_scores = evaluate_imputation_quality_for_all({k: x_test_eval for k, (x_train_eval, x_test_eval, y_train_eval, y_test_eval) in data.items() if k != "Deletion"}, x_test_original_normalized)
            for imputer_name, mae_score in mae_scores.items():
                if imputer_name not in mean_error_scores:
                    mean_error_scores[imputer_name] = []
                mean_error_scores[imputer_name].append(mae_score)

        ### Average scores across folds and save results and plots ###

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

        fig = performance_comparison(mean_scores_per_imputer, "Imputation Method", "Average F1 Score")
        fig.write_image(f"output/{dataset_name}_performance_comparison.png")

        fig = pareto_curve(mae_scores, "Imputation Method", "MAE Score")
        fig.write_image(f"output/{dataset_name}_pareto_curve.png")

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

    return
