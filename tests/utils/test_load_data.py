import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

import pandas as pd

from curatedata.utils.load_data import load_dataset

############################
#    Load Dataset tests    #
############################

def test_load_dataset_returns_correct_shapes():
    x, y = load_dataset("datasets/bccoimbra.csv")
    assert isinstance(x, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert x.shape[0] == y.shape[0]
    assert x.shape[0] == 116
    assert x.shape[1] == 9
    assert y.nunique() == 2
