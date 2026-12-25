import json
from pathlib import Path
from datetime import datetime


def create_training_directory(config_json, run_name=None):

    directory = Path(f"{str(datetime.now()) if not run_name else run_name}_training_run")

    if not directory.is_dir():
        directory.mkdir()
    else:
        raise FileExistsError(f"Please use resume or extend: {directory} already exists.")

    state_json = {
        "time_creation": str(datetime.now()),
        "last_epoch": 0,
        "target_epochs": config_json.num_epochs,
        "training status": "in-progress",
        "evaluated": []}

    with open(directory / "state.json", "w") as f:
        json.dump(state_json, f)

    with open(directory / "config.json", "w") as f:
        json.dump(config_json.__dict__, f)

    return directory
