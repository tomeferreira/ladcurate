import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .preprocessing import one_hot_encode

def load_dataset(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    x = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    x = one_hot_encode(x)
    le = LabelEncoder()
    le.fit(y)
    y = le.transform(y)

    return x, y
