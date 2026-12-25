from helpers.load_config import load_config
from helpers.create_dir import create_dir
from helpers.load_data import load_data
from helpers.train_model import train_model
import torch

def orchestrator(args):
    match args:
        case {'start': config_path, 'resume': None, 'extend': None, 'eval': None, 'name': run_name, 'epochs': None, 'epoch': None}:
            config = load_config(config_path)
            create_dir(config, run_name)
            train_data = load_data(config, train=True)
            test_data = load_data(config, train=False)
            train_model(config, train_data, test_data)

        case {'start': None, 'resume': run_dir, 'extend': None, 'eval': None, 'name': None, 'epochs': None, 'epoch': None}:
            # Resume a training run given the directory of the run
            return run_dir
        case {'start': None, 'resume': None, 'extend': run_dir, 'eval': None, 'name': None, 'epochs': epochs, 'epoch': None}:
            # Extend a training run given the directory of the run
            return run_dir, epochs
        case {'start': None, 'resume': None, 'extend': None, 'eval': run_dir, 'name': None, 'epochs': epochs, 'epoch': epoch, 'force': force}:
            # Evaluate a training run given the directory of the run
            return run_dir, epoch, force
        case _:
            return f"Invalid arguments"