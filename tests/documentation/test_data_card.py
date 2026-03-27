import sys
import pathlib
import json
import os
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.documentation.data_card import DataCard


