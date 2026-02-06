import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error
from sklearn.experimental import enable_iterative_imputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from xgboost import XGBClassifier
from mdatagen.univariate.uMAR import uMAR
from mdatagen.multivariate.mMCAR import mMCAR
from ucimlrepo import fetch_ucirepo

# from src.curatedata.GAIN-master.gain import gain

N_JOBS = 10

def _load_dataset():
    ionosphere = fetch_ucirepo(id=52)
        
    x = ionosphere.data.features
    y = ionosphere.data.targets.to_numpy()[:,0]
    le = LabelEncoder()
    le.fit(y)
    y = le.transform(y)

    return x, y

def __apply_original_types(x_train_split: pd.DataFrame, x_test_split: pd.DataFrame, x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:

    x_train_split = x_train_split.copy()
    x_test_split = x_test_split.copy()

    for col in x_train_split.columns:
        orig_dtype = x[col].dtype

        if pd.api.types.is_integer_dtype(orig_dtype):
            x_train_split[col] = (
                x_train_split[col]
                .round()
                .astype("Int64")
            )
            x_test_split[col] = (
                x_test_split[col]
                .round()
                .astype("Int64")
            )
        else:
            x_train_split.loc[:,col] = x_train_split[col].astype(orig_dtype)
            x_test_split.loc[:,col] = x_test_split[col].astype(orig_dtype)

    return x_train_split, x_test_split

def _split_data(x: pd.DataFrame, y, train_index: list, test_index: list) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x_train_split = x.iloc[train_index]
    y_train_split = pd.Series(y[train_index], index=x_train_split.index)
    x_test_split = x.iloc[test_index]
    y_test_split  = pd.Series(y[test_index],  index=x_test_split.index)

    return x_train_split, x_test_split, y_train_split, y_test_split

def _amputate_data(x_train_split: pd.DataFrame, x_test_split: pd.DataFrame, y_train_split: pd.Series, y_test_split: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:

    # generator = uMAR(X=x_train_split,
    #               y=np.array(y_train_split),
    #               missing_rate=25,
    #               x_miss='Attribute1',
    #               x_obs='Attribute4')
        
    # x_train_split_amputated = generator.lowest()[x_train_split.columns]

    # generator = uMAR(X=x_test_split,
    #               y=np.array(y_test_split),
    #               missing_rate=25,
    #               x_miss='Attribute1',
    #               x_obs='Attribute4')
        
    # x_test_split_amputated = generator.lowest()[x_test_split.columns]

    generator = mMCAR(X=x_train_split, 
                   y=np.array(y_train_split),
                  missing_rate=25)
        
    x_train_split_amputated = generator.random()

    generator = mMCAR(X=x_test_split, 
                   y=np.array(y_test_split),
                  missing_rate=25)
        
    x_test_split_amputated = generator.random()

    __apply_original_types(x_train_split_amputated, x_test_split_amputated, x_train_split)

    return x_train_split_amputated, x_test_split_amputated, y_train_split, y_test_split

def _classify_and_evaluate(x_train_split: pd.DataFrame, x_test_split: pd.DataFrame, y_train_split: pd.Series, y_test_split: pd.Series) -> dict:
    classifiers = {
        "XGBoost": XGBClassifier(n_jobs=N_JOBS),
        "Random Forest": RandomForestClassifier(n_jobs=N_JOBS),
        "SVC": SVC(max_iter=100000000,probability=True),
        "Logistic Regression": LogisticRegression(),
        "kNN": KNeighborsClassifier(n_jobs=N_JOBS)
    }

    scores = {}

    for name, clf in classifiers.items():
        clf.fit(x_train_split, y_train_split)
        score = clf.score(x_test_split, y_test_split)
        scores[name] = score

    return scores

def _impute_missing_values(x_train_split: pd.DataFrame, x_test_split: pd.DataFrame, y_train_split: pd.Series, y_test_split: pd.Series) -> dict:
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

            __apply_original_types(x_train_split_imputed, x_test_split_imputed, x_train_split)

            data[name] = (x_train_split_imputed, x_test_split_imputed, y_train_split, y_test_split)
        else:
            x_train_split = x_train_split.dropna()
            y_train_split = y_train_split[x_train_split.index]
            x_test_split = x_test_split.dropna()
            y_test_split = y_test_split[x_test_split.index]
            data[name] = (x_train_split, x_test_split, y_train_split, y_test_split)

    return data

def __evaluate_imputation_quality(x_train_split: pd.DataFrame, x_train_split_imputed: pd.DataFrame, x_test_split: pd.DataFrame, x_test_split_imputed: pd.DataFrame) -> tuple[float, float]:

    test_mae = mean_absolute_error(x_test_split, x_test_split_imputed)
    train_mae = mean_absolute_error(x_train_split, x_train_split_imputed)

    return train_mae, test_mae

def _evaluate_imputation_quality_for_all(imputed_data: dict[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series], x_train_split: pd.DataFrame, x_test_split: pd.DataFrame) -> dict:
    mae_scores = {}

    for imputer_name, (x_train_split_imputed, x_test_split_imputed, y_train_split, y_test_split) in imputed_data.items():
        print(imputer_name)
        train_mae, test_mae = __evaluate_imputation_quality(x_train_split, x_train_split_imputed, x_test_split, x_test_split_imputed)
        mae_scores[imputer_name] = {"Train MAE": train_mae, "Test MAE": test_mae}

    return mae_scores

def _pareto_curve(mae_scores: dict[str,dict]) -> None:

    pareto_values = { imputer: scores["Test MAE"] for imputer, scores in mae_scores.items()}

    df = pd.DataFrame(
        pareto_values.items(),
        columns=["Imputer", "Score"]
    )

    df = df.sort_values("Score", ascending=False)

    df["Cumulative %"] = df["Score"].cumsum() / df["Score"].sum() * 100

    fig = go.Figure()

    # Bar chart (scores)
    fig.add_trace(
        go.Bar(
            x=df["Imputer"],
            y=df["Score"],
            name="Score",
            yaxis="y1"
        )
    )

    # Cumulative curve
    fig.add_trace(
        go.Scatter(
            x=df["Imputer"],
            y=df["Cumulative %"],
            name="Cumulative %",
            yaxis="y2",
            mode="lines+markers"
        )
    )

    # 80% reference line
    fig.add_trace(
        go.Scatter(
            x=df["Imputer"],
            y=[80] * len(df),
            name="80% Threshold",
            yaxis="y2",
            mode="lines",
            line=dict(dash="dash")
        )
    )

    fig.update_layout(
        title="Pareto Curve – Imputers (Best Classifier)",
        xaxis=dict(
            title="Imputer",
            tickangle=45
        ),
        yaxis=dict(
            title="Score"
        ),
        yaxis2=dict(
            title="Cumulative %",
            overlaying="y",
            side="right",
            range=[0, 100]
        ),
        legend=dict(
            x=0.01,
            y=0.99
        ),
        template="plotly_white"
    )

    fig.show()

    return

def run():

    x, y = _load_dataset()

    skf = StratifiedKFold(n_splits=5)

    scores_list = {}

    for i, (train_index, test_index) in enumerate(skf.split(x, y)):

        x_train_split, x_test_split, y_train_split, y_test_split = _split_data(x, y, train_index, test_index)

        x_train_split_amputated, x_test_split_amputated, y_train_split, y_test_split = _amputate_data(x_train_split, x_test_split, y_train_split, y_test_split)

        data = _impute_missing_values(x_train_split_amputated, x_test_split_amputated, y_train_split, y_test_split)

        for imputer_name, (x_train_split_imputed, x_test_split_imputed, y_train_split, y_test_split) in data.items():
            print(f"Imputer: {imputer_name}")
            scores = _classify_and_evaluate(x_train_split_imputed, x_test_split_imputed, y_train_split, y_test_split)
            print(f"Scores: {scores}")
            if imputer_name not in scores_list:
                scores_list[imputer_name] = []
            scores_list[imputer_name].append(scores)
        
    mae_scores = _evaluate_imputation_quality_for_all({k: v for k, v in data.items() if k != "Deletion"}, x_train_split, x_test_split)

    _pareto_curve(mae_scores)

    avg_scores = {}
    for imputer_name, scores in scores_list.items():    
        avg_scores[imputer_name] = {name: sum(score[name] for score in scores) / len(scores) for name in scores[0].keys()}
    print("\nAverage Scores:")
    for imputer_name, scores in avg_scores.items():
        print(f"Imputer: {imputer_name}")
        print(f"Scores: {scores}")

        

    return

if __name__=='__main__':
    run()