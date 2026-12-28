from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_model(weights, spk_rec, mem_rec, save_dir, epoch):

    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    weights = weights.detach().cpu().numpy()
    spk_rec = spk_rec.detach().cpu().numpy()
    mem_rec = mem_rec.detach().cpu().numpy()

    plot_weights(weights, save_dir / f"weights_{epoch:03d}.png", epoch)
    plot_activity(spk_rec, mem_rec, save_dir / f"activity_{epoch:03d}.png", epoch)


def plot_weights(weights, save_path, epoch):

    num_neurons = weights.shape[0]

    maps = weights.reshape(num_neurons, -1, 28, 28)
    num_channels = maps.shape[1]

    cols = int(np.ceil(np.sqrt(num_neurons)))
    rows = int(np.ceil(num_neurons / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * num_channels, rows * 1.2), squeeze=False)

    for ax in axes.flat:
        ax.axis("off")

    for i in range(num_neurons):
        ax = axes.flat[i]
        ax.imshow(np.hstack(maps[i]), cmap="gray", vmin=0, vmax=1)
        ax.set_title(i, fontsize=6, pad=2)

        if num_channels == 2:
            ax.axvline(27.5, color="red", linewidth=0.5)

    title = "left: ON, right: OFF" if num_channels == 2 else "no LGN"
    fig.suptitle(f"Input weights after epoch {epoch} ({title})")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_activity(spk_rec, mem_rec, save_path, epoch):

    num_steps, num_neurons = spk_rec.shape
    colors = plt.cm.turbo(np.linspace(0, 1, num_neurons))

    fig, (spk_ax, mem_ax) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    steps, neurons = np.nonzero(spk_rec)
    spk_ax.scatter(steps, neurons, color=colors[neurons], s=12)
    spk_ax.set_ylim(-1, num_neurons)
    spk_ax.set_ylabel("Neuron")
    spk_ax.set_title(f"Output spikes after epoch {epoch}")

    for i in range(num_neurons):
        mem_ax.plot(mem_rec[:, i], color=colors[i], linewidth=0.8, alpha=0.6)

    mem_ax.set_ylim(0, mem_rec[:-1].max() * 1.1)
    mem_ax.set_xlim(-2, num_steps + 1)
    mem_ax.set_xlabel("Timestep")
    mem_ax.set_ylabel("Membrane potential")
    mem_ax.set_title("Membrane potential")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)