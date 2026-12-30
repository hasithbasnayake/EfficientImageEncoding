import torch
from pathlib import Path
from run.state import load_state
from run.create_dir import create_dir
from training.train_model import train_model
from run.config import load_config
from run.save_file import save_file
from preprocessing.load_data import load_data
from training.eval_model import eval_model
from model.model import Net


def orchestrator(args):

    if args["start"]:

        config_path = args["start"]
        run_name = args["name"]

        config = load_config(config_path)
        directory = create_dir(config, run_name)

        return train_model(directory)

    elif args["resume"]:

        model_dir = args["resume"]

        if args["target_epoch"] is not None:
            state = load_state(f"{model_dir}/state.json")
            state.target_epoch = args["target_epoch"]
            save_file(f"{model_dir}/state.json", state.__dict__)

        return train_model(model_dir)

    elif args["eval"]:

        model_dir = args["eval"]
        epoch_dir = Path(f"{model_dir}/{args['epoch']}_epoch")

        config = load_config(f"{model_dir}/config.json")

        decoder_loader = load_data(config, batch_size=100, train=True)
        test_loader = load_data(config, batch_size=100, train=False)

        model = Net(
            num_input=config.num_input,
            num_output=config.num_output,
            beta=config.beta,
            threshold=config.threshold,
            reset_mechanism=config.reset_mechanism,
            seed=config.seed
        )

        model.load_state_dict(torch.load(epoch_dir / "model.pt", weights_only=True))

        results = eval_model(model, decoder_loader, test_loader, config.num_steps, epoch_dir)
        print(results)

        return results

    else:
        return "Invalid arguments"