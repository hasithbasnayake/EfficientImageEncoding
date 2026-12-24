def orchestrator(args):
    match args:
        case {'start': config_path, 'resume': None, 'extend': None, 'eval': None, 'name': run_name, 'epochs': None, 'epoch': None}:
            return config_path, run_name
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