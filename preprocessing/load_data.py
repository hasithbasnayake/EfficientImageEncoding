import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from preprocessing.latency import latency
from preprocessing.spike_dataset import SpikeDataset
from preprocessing.difference_of_gaussians import lgn_preprocessing


def load_data(config, batch_size=1, train=True):

    dataset = torchvision.datasets.FashionMNIST(root="assets/data/", train=train, transform=transforms.ToTensor(), download=True)

    dataset_size = config.train_size if train else config.test_size

    org_dataset_imgs = dataset.data[:dataset_size].unsqueeze(1)
    org_dataset_imgs = org_dataset_imgs.float() / 255

    dataset_labels = dataset.targets[:dataset_size]

    if config.LGN_preprocessing:

        shape = config.kernel
        ctr = (1/3) * shape.x
        sur = (2/3) * shape.x

        dataset_imgs = lgn_preprocessing(org_dataset_imgs, shape, ctr, sur, threshold=config.preprocessing_threshold)

    else:
        dataset_imgs = org_dataset_imgs

    latency_imgs = latency(dataset_imgs, config.num_steps)
    latency_imgs = latency_imgs.flatten(start_dim=1)

    spike_set = SpikeDataset(latency_images=latency_imgs, images=org_dataset_imgs, labels=dataset_labels, num_steps=config.num_steps)

    loader = DataLoader(spike_set, batch_size=batch_size, shuffle=train)

    return loader