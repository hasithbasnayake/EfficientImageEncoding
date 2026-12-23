import argparse
from pathlib import Path
from datetime import datetime
import json
import dataclasses
from pydantic.dataclasses import dataclass
from pydantic import ConfigDict
from typing import NamedTuple
import torch

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from preprocessing.latency import latency
from preprocessing.spike_dataset import SpikeDataset
from preprocessing.difference_of_guassians import lgn_preprocessing
from learning.learning import update_weights

from model.model import Net

# Plan to modularize everything?
# Move the CLI parser to its own file
# Make a train.py file that's just the orchestrator
# You can move each respective function to its own file into each respective folder
# Like load dataset should go in preprocessing
#

def parse_cli_arguments():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-s", "--start", type=Path, metavar="CONFIG",
                      help="Path to config.json to start a new run")
    mode.add_argument("-r", "--resume", type=Path, metavar="RUN_DIR",
                      help="Path to model_directory to continue a run")
    mode.add_argument("-ex", "--extend", type=Path, metavar="RUN_DIR",
                      help="Path to model_directory to extend a run")
    mode.add_argument("-ev", "--eval", type=Path, metavar="RUN_DIR",
                      help="Path to model_directory/model to evaluate")

    parser.add_argument("--name")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--force", action="store_true")

    args = parser.parse_args()

    if args.extend is None and args.epochs is not None:
        parser.error("--epochs only applies to --extend")

    if args.start is None and args.name is not None:
        parser.error("--name only applies to --start")

    if args.eval is None and args.epoch is not None:
        parser.error("--epoch only applies to --eval")

    if args.extend is not None and args.epochs is None:
        parser.error("--extend requires --epochs")

    if args.force and args.eval is None:
        parser.error("--force only applies to --eval")

    return args

def orchestrator(args):
    match args:
        case {'start': config_path, 'resume': None, 'extend': None, 'eval': None, 'name': run_name, 'epochs': None, 'epoch': None}:
            config_json = validate_config(config_path)
            directory = create_training_directory(config_json, run_name)
            train_model(directory)

            return config_path, run_name

            # It should read the config within the directory
            # And resume the run, in order to resume the run it needs...
            # The curr epoch (from state.json), the number of epochs to train for (state.json, target epochs, we don't want to use config.json because that might be outdated due to extend)
            # Well what does train need, it needs a block to read the curr epoch and the target epoch

        case {'start': None, 'resume': run_dir, 'extend': None, 'eval': None, 'name': None, 'epochs': None, 'epoch': None}:
            # Resume a training run given the directory of the run
            train_model(run_dir)
            return run_dir
        case {'start': None, 'resume': None, 'extend': run_dir, 'eval': None, 'name': None, 'epochs': epochs, 'epoch': None}:
            extend_state(run_dir, epochs)
            train_model(run_dir)
            return run_dir, epochs
        case {'start': None, 'resume': None, 'extend': None, 'eval': run_dir, 'name': None, 'epochs': epochs, 'epoch': epoch, 'force': force}:
            # Evaluate a training run given the directory of the run
            return run_dir, epoch, force
        case _:
            return f"Invalid arguments"

class Kernel(NamedTuple):
    x: int
    y: int

class STDPParameters(NamedTuple):
    A_plus: float
    A_minus: float
    tau: float
    mu_plus: float
    mu_minus: float

class WTAParameters(NamedTuple):
    num: int
    performWTA: bool

@dataclass(config=ConfigDict(strict=True))
class Config:
    num_input: int
    num_output: int
    beta: float
    threshold: int
    reset_mechanism: str
    seed: int
    train_size: int
    test_size: int
    num_epochs: int
    eval_every: int
    LGN_preprocessing: bool
    preprocessing_threshold: float
    kernel: Kernel
    num_steps: int
    WTA: bool
    wta_parameters: WTAParameters
    stdp_parameters: STDPParameters


# Validate the provided config
# Create a directory, error if that directory exists
# Write the config to the directory
# Create state.json in the directory

# Kick off run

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

# What should train_model take in? Train model should take in the directory name, then it should read the directory to read the config, read the state, and read the last model
# It needs to read the state and config
# Check training status in state
# Check current model in state
# Load that model
# Continue training
# Running eval

# What are the possible cases of training status
# in-progress, completed,

def load_training_set(config_json):

    training_set = torchvision.datasets.FashionMNIST(root="assets/data/", train=True, transform=transforms.ToTensor(), download=True)

    training_images = training_set.data.unsqueeze(1)
    training_images = training_images.float() / 255

    training_labels = training_set.targets

    shape = config_json["kernel"]
    ctr = (1/3) * shape[0]
    sur = (2/3) * shape[0]
    threshold = config_json["preprocessing_threshold"]

    training_images = lgn_preprocessing(training_images, shape, ctr, sur, threshold=threshold)
    latency_images = latency(training_images)

    latency_images = latency_images.flatten(start_dim=1)

    spike_set = SpikeDataset(latency_images=latency_images, images=training_images, labels=training_labels, num_steps=255)

    loader = DataLoader(spike_set, batch_size=1, shuffle=True)

    return loader

def extend_state(directory, target_epochs):
    with open(directory / "state.json", "r") as f:
        state_json = json.load(f)

        state_json["training status"] = "in-progress"
        state_json["target_epochs"] = target_epochs


def train_model(directory):

    with open(directory / "state.json", "r") as f:
        state_json = json.load(f)

    with open(directory / "config.json", "r") as f:
        config_json = json.load(f)

    model = Net(
        num_input = config_json["num_input"],
        num_output = config_json["num_output"],
        beta = config_json["beta"],
        threshold = config_json["threshold"],
        reset_mechanism = config_json["reset_mechanism"],
        seed = config_json["seed"]
    )

    if not state_json["last_epoch"]:
        curr_epoch = state_json["last_epoch"]
        model = torch.load(f"{directory}/{curr_epoch}_epoch", model, weights_only=True)
    else:
        curr_epoch = 0

    target_epochs = state_json["target_epochs"]
    eval_every = config_json["eval_every"]

    loader = load_training_set(config_json)

    for epoch in range(curr_epoch, target_epochs):
        for spikes, images, label in loader:

            with torch.no_grad():
                spk_rec, mem_rec = model.forward(spikes.squeeze())

                weight_update = update_weights(model.fc1.weight, spikes.squeeze(), spk_rec, 1, True, config_json["stdp_parameters"])

                model.fc1.weight += weight_update
                model.fc1.weight.clamp_(0, 1)

        if epoch % eval_every == 0:

            curr_epoch_folder = Path(f"{directory}/{curr_epoch}_epoch")
            curr_epoch_folder.mkdir()
            torch.save(model.state_dict(), f"{curr_epoch_folder}/model.pt")

            eval_model()

    with open(directory / "state.json", "w") as f:
        state_json = json.load(f)
        state_json["training status"] = "completed"

def eval_model(directory, epoch):
    return None


if __name__ == '__main__':

    args = parse_cli_arguments()

    orchestrator(vars(args))

    # print(args.start)

    # train_model(args.start)

    # I need to write the set of helper functions that I can call from the match case, I believe I already started writing start_run
