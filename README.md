# EfficientImageEncoding

My research code, re-architected and rewritten for efficiency, clarity, and reproducibility. 

The human brain possess an incredible ability to represent high-dimensional visual stimuli in comparatively few neurons. 
For instance, the optic nerve must encode the information provided by over 100 million photoreceptors in just 1 million neurons 
leading to the human brain. 

In order to do so, the brain must utilize a highly-efficient encoding scheme where neurons learn to respond only to the most salient
features of an image. It's theorized for visual processing, the brain utilizes a sparse, parts-based encoding scheme. 

### Runs 

The repository makes use a JSON config defined in the repository root to set the hyperparameters for training a SNN. The default config 
included in this repository `research_config.json` is an example configuration to replicate the findings in my research. 

**Start a training run**

`python train.py --start [config_filepath]`

You can also specify a filename, otherwise it will create a directory to store the output of training runs based on the current date and time.

`python train.py --start [config_filepath] --run_name [model_dir]`

**Resume a training run**

`python train.py --resume [model_dir]`

Will resume a training run to the number of epochs specified by the configuration this run was created off of. If you'd like to extend training

`python train.py --resume [config_filepath] --extend [num_epochs]`

**Evaluate a training run**

`python train.py --eval [model_dir] --epoch [epoch]`

Requires the `--epoch` flag, evaluates a model in the chosen directory at that epoch.

### Reproduce my research 

Run `python train.py --start research_config.json` from the repository root. 

### More reading  

Spiking Neural Networks are fascinating, here's additional reading on the topic. 

