# EfficientImageEncoding

My research code, re-architected and rewritten for efficiency, clarity, and reproducibility. This README is a work in progress.

The human brain possesses an incredible ability to represent high-dimensional visual stimuli in comparatively few neurons. 
For instance, the optic nerve must encode the information provided by over 100 million photoreceptors in just 1 million neurons leading to the brain.

To do so, the brain must use a highly efficient encoding scheme in which neurons learn to respond only to the most salient features of an image. 
It's theorized that, for visual processing, the brain uses a sparse, parts-based encoding scheme.

In my research, I showed that a spiking neural network (SNN) trained on MNIST and Fashion-MNIST could learn a sparse, parts-based encoding scheme 
given winner-take-all (WTA) inhibition and LGN preprocessing. The results also suggested that the emergence of a parts-based encoding scheme depends 
partly on the complexity of the training dataset, in addition to competitive inhibition.

_I wrote the research code with minimal help from AI tools, mostly used for plotting functions and debugging.
It uses the machine learning libraries SNNTorch and PyTorch._

### Training 

A full training run is now defined by a singular JSON config. The fields are defined in `run/config.py` and allow a user to set overall training, STDP, and WTA hyperparameters.

The default config included in this repository `config_research_example.json` is an example configuration that can be used to replicate the findings in my research. 

**Start a training run**

`python train.py --start [config_filepath] --name [run_name]`

- Start takes two arguments, the mandatory `config_filepath` which specifies the config file to instantiate the training run 
- It will also take an optional `name` argument to specify the name of the directory to store the output of training runs, otherwise it will name it after the current date and time.

**Resume a training run**

`python train.py --resume [model_dir] --target_epoch [target_epoch]`

- Resume takes two arguments, the mandatory `model_dir` which specifies the directory to resume the training run on, automatically resuming from the last trained epoch 
- It will also take an optional `target_epoch` argument to extend the training to the specified epoch.

**Evaluate a training run**

`python train.py --eval [model_dir] --epoch [epoch]`

- Eval takes two arguments, the mandatory `model_dir` which specifies the directory to evaluate.
- It will also take a mandatory `epoch` argument which specifies the epoch within the directory to evaluate. 

### Reproduce my research 

Run `python train.py --start config_research_example.json` from the repository root. 

_Last updated 12.29.26 - Hasith Basnayake_