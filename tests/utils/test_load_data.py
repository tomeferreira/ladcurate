import sys
import pathlib
import pytest
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.utils.load_data import load_dataset

############################
#    Load Dataset tests    #
############################

def test_load_dataset_returns_correct_shapes():
    df = load_dataset("datasets_validation_patterns/bccoimbra.csv")
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (116, 10)
    assert df[df.columns[-1]].nunique() == 2

def test_unsupported_extension_raises():
    with pytest.raises(ValueError, match="Unsupported file extension"):
        load_dataset("data.xyz")
