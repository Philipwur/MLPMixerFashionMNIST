"""Training curves of the MLP-Mixer run in mlp_mixer.ipynb.

(a) training loss against epoch
(b) training accuracy (line) and test accuracy after each epoch (circles)

Reads  training_curves.csv, written by the last cell of the notebook
Writes training_curves.pdf and training_curves.png next to this script
Run:   python plot_training.py
"""

from pathlib import Path

import pandas as pd

import figstyle as fs

HERE = Path(__file__).resolve().parent
C_TRAIN, C_TEST = fs.INK, fs.ORANGE


def panel_loss(ax, curves):
    loss = curves[curves.series == "train loss"]
    ax.plot(loss.epoch, loss.value, color=C_TRAIN)
    ax.set_xlim(0, 30)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")


def panel_accuracy(ax, curves):
    train = curves[curves.series == "train acc"]
    test = curves[curves.series == "test acc"]
    ax.plot(train.epoch, 100 * train.value, color=C_TRAIN)
    ax.plot(test.epoch, 100 * test.value, ls="none", markersize=3.6, markeredgewidth=0.9,
            **fs.marker(C_TEST, "o", filled=False))
    ax.text(31.4, 100 * train.value.iloc[-1], "Train", va="center", fontsize=8.5)
    ax.text(31.4, 100 * test.value.iloc[-1], "Test", va="center", fontsize=8.5)
    ax.set_xlim(0, 37)                      # room for the two labels right of the last epoch
    ax.set_xticks([0, 10, 20, 30])
    ax.set_ylim(70, 96)
    ax.set_yticks([70, 80, 90])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")


def main():
    curves = pd.read_csv(HERE / "training_curves.csv")
    fs.style()
    fig, (a, b) = fs.figure(fs.TEXT_WIDTH_MM, 54, ncols=2)
    panel_loss(a, curves)
    panel_accuracy(b, curves)
    fs.letters((a, b))
    fig.tight_layout(pad=0.4, w_pad=1.4)
    fs.save(fig, HERE / "training_curves")

    for name in ("train loss", "train acc", "test acc"):
        print(f"final {name}: {curves[curves.series == name].value.iloc[-1]:.3f}")


if __name__ == "__main__":
    main()
