from pydantic.dataclasses import dataclass
from pydantic import ConfigDict
from typing import NamedTuple

@dataclass(config=ConfigDict(strict=True))
class Config:
    num_input: int
    num_output: int
    beta: float
    threshold: int
    reset_mechanism: str
    seed: int
    train_size: int
    test_size: int
    num_epochs: int
    eval_every: int
    LGN_preprocessing: bool
    preprocessing_threshold: float
    kernel: Kernel
    num_steps: int
    wta_parameters: WTAParameters
    stdp_parameters: STDPParameters

class Kernel(NamedTuple):
    x: int
    y: int

class STDPParameters(NamedTuple):
    A_plus: float
    A_minus: float
    tau: float
    mu_plus: float
    mu_minus: float

class WTAParameters(NamedTuple):
    perform_wta: bool
    strict: bool
    num_wta: int

