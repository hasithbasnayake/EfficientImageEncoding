import torch
from pathlib import Path
from learning.learning import update_weights
from model.model import Net
from preprocessing.load_data import load_data
from run.config import load_config
from run.state import load_state
from run.save_file import save_file
from training.plot_model import plot_model
from training.eval_model import eval_model
from tqdm import tqdm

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

    if state.last_epoch:
        model.load_state_dict(torch.load(f"{directory}/{state.last_epoch}_epoch/model.pt", weights_only=True))

    train_loader = load_data(config, batch_size=1, train=True)
    decoder_loader = load_data(config, batch_size=100, train=True)
    test_loader = load_data(config, batch_size=100, train=False)

    sample_spikes, _, _ = train_loader.dataset[0]

    if state.last_epoch == 0:
        model_baseline_folder = Path(f"{directory}/0_epoch")
        model_baseline_folder.mkdir(exist_ok=True)
        eval_model(model, decoder_loader, test_loader, config.num_steps, model_baseline_folder)

    for epoch in range(state.last_epoch, state.target_epoch):

        torch.manual_seed(config.seed + epoch)

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{state.target_epoch}", unit="img")

        for spikes, images, label in progress:

            with torch.no_grad():
                spk_rec, mem_rec = model.forward(spikes.squeeze())

                weight_update = update_weights(model_weights=model.fc1.weight,
                                               input_spikes=spikes.squeeze(),
                                               spk_rec=spk_rec,
                                               config=config)

                model.fc1.weight += weight_update
                model.fc1.weight.clamp_(0, 1)

            progress.set_postfix(strengthened=(weight_update > 0).sum().item(), refresh=False)

        with torch.no_grad():
            spk_rec, mem_rec = model.forward(sample_spikes)

        plot_model(model.fc1.weight, spk_rec, mem_rec, f"{directory}/plots", epoch + 1)

        if (epoch + 1) % config.eval_every == 0 or (epoch + 1) == state.target_epoch:

            curr_epoch_folder = Path(f"{directory}/{epoch + 1}_epoch")
            curr_epoch_folder.mkdir()
            torch.save(model.state_dict(), f"{curr_epoch_folder}/model.pt")

            state.last_epoch = epoch + 1
            save_file(f"{directory}/state.json", state.__dict__)

            eval_model(model, decoder_loader, test_loader, config.num_steps, curr_epoch_folder)

    return None