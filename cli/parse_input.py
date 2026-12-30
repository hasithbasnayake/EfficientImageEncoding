import argparse
from pathlib import Path

def parse_input():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-s", "--start", type=Path, metavar="CONFIG",
                      help="Path to config_research_example.json to start a new run")
    mode.add_argument("-r", "--resume", type=Path, metavar="RUN_DIR",
                      help="Path to model_directory to continue a run, can extend a run with '--target_epoch'")
    mode.add_argument("-ev", "--eval", type=Path, metavar="RUN_DIR",
                      help="Path to model_directory to evaluate, requires an epoch with '--epoch'")

    parser.add_argument("--name")
    parser.add_argument("--target_epoch", type=int)
    parser.add_argument("--epoch", type=int)

    args = parser.parse_args()

    if args.start is None and args.name is not None:
        parser.error("--name only applies to --start")

    if args.eval is None and args.epoch is not None:
        parser.error("--epoch only applies to --eval")

    if args.eval is not None and args.epoch is None:
        parser.error("--epoch is required for --eval")

    if args.resume is None and args.target_epoch is not None:
        parser.error("--target_epoch only applies to --resume")

    return args
