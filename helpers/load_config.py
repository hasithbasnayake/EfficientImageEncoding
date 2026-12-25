import json
import dataclasses
from setup.config import Config

def validate_config(config_path):

    # Can change to a try / catch block to turn this into a more generic function to validate or load a config

    with open(config_path, "r") as f:
        data = json.load(f)

    required_keys = {field.name for field in dataclasses.fields(Config)}

    missing_keys = required_keys - data.keys()
    extra_keys = data.keys() - required_keys

    if missing_keys or extra_keys:
        raise ValueError(
            f"Bad config. \n Missing: {sorted(missing_keys) or ''} \n Unexpected: {sorted(extra_keys) or ''}.")

    config_json = Config(**data)

    return config_json