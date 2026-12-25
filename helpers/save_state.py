import json

def extend_state(directory, target_epochs):
    with open(directory / "state.json", "r") as f:
        state_json = json.load(f)

        state_json["training status"] = "in-progress"
        state_json["target_epochs"] = target_epochs