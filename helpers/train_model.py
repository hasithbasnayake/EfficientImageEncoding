import torch
from pathlib import Path
from learning.learning import update_weights
from model.model import Net
import json
from helpers.load_data import load_data
from helpers.eval_model import eval_model
from helpers.load_config import load_config
from helpers.load_state import load_state


def train_model(directory):

    config = load_config(f"{directory}/config.json")
    state = load_state(f"{directory}/state.json")

    model = Net(
        num_input = config.num_input,
        num_output = config.num_output,
        beta = config.beta,
        threshold = config.threshold,
        reset_mechanism = config.reset_mechanism,
        seed = config.seed
    )

    train_loader = load_data(config, train=True)
    test_loader = load_data(config, train=False)

    for curr_epoch in range(state.last_epoch, state.target_epoch):

        torch.manual_seed(config.seed)

        for spikes, images, label in train_loader:

            with torch.no_grad():
                spk_rec, mem_rec = model.forward(spikes.squeeze())

                weight_update = update_weights(model.fc1.weight, spikes.squeeze(), spk_rec, 1, True, config.stdp_parameters, config.num_steps)

                model.fc1.weight += weight_update
                model.fc1.weight.clamp_(0, 1)

        if curr_epoch % config.eval_every == 0:

            curr_epoch_folder = Path(f"{directory}/{curr_epoch}_epoch")
            curr_epoch_folder.mkdir()
            torch.save(model.state_dict(), f"{curr_epoch_folder}/model.pt")

            eval_model()

    with open(directory / "state.json", "w") as f:
        state_json = json.load(f)
        state_json["training status"] = "completed"

