# EfficientImageEncoding

My research code, re-architected and rewritten for efficiency, clarity, and reproducibility. This README is a work-in-progress.

The human brain possess an incredible ability to represent high-dimensional visual stimuli in comparatively few neurons. 
For instance, the optic nerve must encode the information provided by over 100 million photoreceptors in just 1 million neurons 
leading to the human brain. 

In order to do so, the brain must utilize a highly-efficient encoding scheme where neurons learn to respond only to the most salient
features of an image. It's theorized for visual processing, the brain utilizes a sparse, parts-based encoding scheme. 

In my research, I showed that a Spiking Neural Network trained on MNIST and FashionMNIST could learn a sparse, parts-based encoding scheme
given competitive mechanisms like winner-take-all inhibition and LGN preprocessing. Furthermore, the results showed that the emergence of a parts-based
encoding scheme could partly be based on the complexity of the training dataset in addition to the presence of competitive inhibitory mechanics.

_All research code was written by me with the minimal help of AI tooling, mostly used to write the plotting functions and debugging. The code makes use of libraries like SNNTorch, PyTorch_

### Training 

A full training run can now be defined by a singular JSON config defined in the repository. The fields are defined in `run/config.py` and allow a user
to set training, STDP, and WTA hyperparameters.

The default config included in this repository `config_research_example.json` is an example configuration that can be used to replicate the findings in my research. 

**Start a training run**

`python train.py --start [config_filepath] --run_name [run_name]`

- Start takes two arguments, the mandatory `config_filepath` which specifies the config file to instantiate the training run on 
- It will also take an optional `run_name` argument to specify the name of the directory to store the output of training runs, otherwise it will name it after the current date and time.

**Resume a training run**

`python train.py --resume [model_dir] --target_epoch [target_epoch]`

- Resume takes two arguments, the mandatory `model_dir` which specifies the directory to resume the training run on, automatically resuming from the last trained epoch 
- It will also take an optional `target_epoch` argument to extend the training to the specified epoch.

**Evaluate a training run**

`python train.py --eval [model_dir] --epoch [epoch]`

- Eval takes two arguments, the mandatory `model_dir` which specifies the directory to evaluate on.
- It will also take a mandatory `target_epoch` argument which specifies the epoch within the directory to evaluate. 

### Reproduce my research 

Run `python train.py --start config_research_example.json` from the repository root. 

### More reading  

WIP
