from helpers.load_config import load_config
from helpers.create_dir import create_dir
from helpers.train_model import train_model

def orchestrator(args):

    if args["start"]:

        config_path = args["start"]
        run_name = args["name"]

        config = load_config(config_path)
        directory = create_dir(config, run_name)

        return train_model(directory)

    elif args["resume"]:

        return None

    elif args["eval"]:

        return None

    else:
        return "Invalid arguments"