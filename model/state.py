from pydantic.dataclasses import dataclass
from pydantic import ConfigDict

@dataclass(config=ConfigDict(strict=True))
class State:
    time_creation: str
    last_epoch: int
    target_epoch: int



