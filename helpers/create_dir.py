from pathlib import Path
from datetime import datetime
from helpers.save_file import save_file
from setup.state import State

def create_dir(config, run_name=None):

    curr_time = str(datetime.now())
    directory = Path(f"{curr_time if not run_name else run_name}_training_run")

    if not directory.is_dir():
        directory.mkdir()
    else:
        raise FileExistsError(f"Please use resume or extend: {directory} already exists.")

    state = State(time_creation=curr_time,
                  last_epoch=0,
                  target_epoch=config.num_epochs)

    save_file(f"{directory}/state.json", state.__dict__)
    save_file(f"{directory}/config.json", config.__dict__)

    return directory
