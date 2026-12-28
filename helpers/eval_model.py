from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.linear_model import LinearRegression
from skimage.metrics import structural_similarity

from helpers.save_file import save_file


def eval_model(model, decoder_loader, test_loader, num_steps, save_dir):

    save_dir = Path(save_dir)

    train_X, train_Y = get_first_spikes(model, decoder_loader, num_steps)
    test_X, test_Y = get_first_spikes(model, test_loader, num_steps)

    decoder = LinearRegression()
    decoder.fit(train_X, train_Y)

    reconstructions = decoder.predict(test_X)

    # Baseline: guess the average training image every time
    mse = ((reconstructions - test_Y) ** 2).mean()
    baseline_mse = ((train_Y.mean(axis=0) - test_Y) ** 2).mean()

    ssim = sum(
        structural_similarity(org.reshape(28, 28), rec.reshape(28, 28), data_range=1.0)
        for org, rec in zip(test_Y, reconstructions)
    ) / len(test_Y)

    results = {
        "mse": float(mse),
        "baseline_mse": float(baseline_mse),
        "improvement": float(1 - mse / baseline_mse),
        "ssim": float(ssim),
    }

    save_file(save_dir / "eval.json", results)
    plot_reconstructions(test_Y, reconstructions, save_dir / "reconstructions.png")

    return results


def get_first_spikes(model, loader, num_steps):

    X, Y = [], []

    for spikes, images, labels in loader:

        spikes = spikes.transpose(0, 1)

        with torch.no_grad():
            spk_rec, _ = model.forward(spikes)

        fired, first_spike = spk_rec.max(dim=0)
        first_spike = torch.where(fired == 0, num_steps, first_spike)

        X.append(first_spike)
        Y.append(images.flatten(start_dim=1))

    return torch.cat(X).numpy(), torch.cat(Y).numpy()


def plot_reconstructions(originals, reconstructions, save_path, num_images=10):

    num_images = min(num_images, len(originals))

    fig, axes = plt.subplots(2, num_images, figsize=(num_images * 1.5, 3.5), squeeze=False)

    for i in range(num_images):
        axes[0, i].imshow(originals[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(reconstructions[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[0, i].axis("off")
        axes[1, i].axis("off")

    fig.suptitle("Top: original, bottom: reconstruction")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)