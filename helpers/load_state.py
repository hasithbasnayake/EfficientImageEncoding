import json
from dataclasses import fields
from setup.state import State

def load_state(state_path):

    with open(state_path, "r") as f:
        data = json.load(f)

    required_keys = {field.name for field in fields(State)}

    missing_keys = required_keys - data.keys()
    extra_keys = data.keys() - required_keys

    if missing_keys or extra_keys:
        raise ValueError(
            f"Bad config. \n Missing: {sorted(missing_keys) or ''} \n Unexpected: {sorted(extra_keys) or ''}.")

    return State(**data)
