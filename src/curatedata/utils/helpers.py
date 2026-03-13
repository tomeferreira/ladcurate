import os
import yaml

def load_config() -> dict:
    path = os.path.join("src","curatedata","resources","config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
