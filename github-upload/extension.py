"""Task 4 extension: replay saved classifier states.

This script does not retrain anything. It loads the 301 saved (W, b) pairs,
draws three representative states on the same probe grid, and plots the
supplied training/validation accuracy history.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import CLASS_COLORS, CLASS_NAMES, draw_frame


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "outputs"
EPOCHS = (0, 15, 300)


def main():
    OUT.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])

    with np.load(DATA / "learning_states.npz") as saved:
        weights, biases = saved["weights"], saved["biases"]

    history = np.genfromtxt(
        DATA / "learning_history.csv", delimiter=",", names=True
    )
    epochs = history["epoch"].astype(int)
    train_acc = history["train_accuracy"]
    val_acc = history["val_accuracy"]

    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.4, 160), np.linspace(-0.1, 2.9, 120)
    )
    probes = np.column_stack([xx.ravel(), yy.ravel()])

    fig = plt.figure(figsize=(13, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    for ax, epoch in zip(axes, EPOCHS):
        draw_frame(
            ax, (weights[epoch], biases[epoch]),
            probes, xx.shape, X, y, scaler=scaler,
        )
        acc = val_acc[epoch]
        ax.set_title(
            f"Epoch {epoch} · validation {acc:.1%} ({int(round(acc * 45))}/45)"
        )

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color=color,
               markeredgecolor="black", label=name)
        for color, name in zip(CLASS_COLORS, CLASS_NAMES)
    ]
    axes[0].legend(handles=handles, loc="lower right", fontsize=7, frameon=True)

    curve = fig.add_subplot(gs[1, :])
    curve.plot(epochs, train_acc, label="Training accuracy", linewidth=1.6)
    curve.plot(epochs, val_acc, label="Validation accuracy", linewidth=1.6)
    for epoch in EPOCHS:
        curve.axvline(epoch, color="#888780", linestyle="--", linewidth=0.8)
    curve.set_xlim(epochs.min(), epochs.max())
    curve.set_ylim(0.0, 1.0)
    curve.set_xlabel("Epoch")
    curve.set_ylabel("Accuracy")
    curve.set_title("Accuracy of the saved states on the same 105/45 split")
    curve.grid(alpha=0.25)
    curve.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "Task 4 extension: watching the learned decision regions change",
        fontsize=14,
    )
    fig.savefig(OUT / "learning_replay.png", dpi=160)
    plt.close(fig)

    print("SAVED learning_replay.png")
    for epoch in EPOCHS:
        print(
            f"epoch {epoch:>3}: train {train_acc[epoch]:.1%}, "
            f"validation {val_acc[epoch]:.1%}"
        )


if __name__ == "__main__":
    main()
