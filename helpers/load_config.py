import json
from dataclasses import fields
from model.config import Config

def load_config(config_path):

    with open(config_path, "r") as f:
        data = json.load(f)

    required_keys = {field.name for field in fields(Config)}

    missing_keys = required_keys - data.keys()
    extra_keys = data.keys() - required_keys

    if missing_keys or extra_keys:
        raise ValueError(
            f"Bad config. \n Missing: {sorted(missing_keys) or ''} \n Unexpected: {sorted(extra_keys) or ''}.")

    return Config(**data)