import sys
import pathlib
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.utils.helpers import load_config

def test_load_config():
	config = load_config()
	assert isinstance(config, dict)
	assert "paths" in config
	assert "prompts" in config["paths"]
	assert "schemas" in config["paths"]
	assert "logs" in config["paths"]