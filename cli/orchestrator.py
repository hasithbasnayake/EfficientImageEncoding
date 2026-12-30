from run.state import load_state
from run.create_dir import create_dir
from training.train_model import train_model
from run.config import load_config
from run.save_file import save_file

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



        eval_model(model, decoder_loader, test_loader, config.num_steps, Path(f"{directory}/{0}_epoch"))

    else:
        return "Invalid arguments"