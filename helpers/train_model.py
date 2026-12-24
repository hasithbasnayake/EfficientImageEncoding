import torch
from pathlib import Path
from learning.learning import update_weights
from model.model import Net
import json
from load_training_set import load_training_set
from eval_model import eval_model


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

