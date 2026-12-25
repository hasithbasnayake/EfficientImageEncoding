import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from preprocessing.latency import latency
from preprocessing.spike_dataset import SpikeDataset
from preprocessing.difference_of_guassians import lgn_preprocessing


def load_data(config, train=True):

    # What's in config that affects load_data?
    # LGN_preprocessing
    # preprocessing threshold
    # train_size
    # test_size
    # seed?
    # kernel
    # num_steps
    # WTA
    # WTA parameters

    training_set = torchvision.datasets.FashionMNIST(root="assets/data/", train=train, transform=transforms.ToTensor(), download=True)

    training_images = training_set.data.unsqueeze(1)
    training_images = training_images.float() / 255

    training_labels = training_set.targets

    shape = config.kernel
    ctr = (1/3) * shape[0]
    sur = (2/3) * shape[0]
    threshold = config.preprocessing_threshold

    training_images = lgn_preprocessing(training_images, shape, ctr, sur, threshold=threshold)
    latency_images = latency(training_images)

    latency_images = latency_images.flatten(start_dim=1)

    spike_set = SpikeDataset(latency_images=latency_images, images=training_images, labels=training_labels, num_steps=255)

    loader = DataLoader(spike_set, batch_size=1, shuffle=True)

    return loader