"""Figures for the README, drawn from the files that mlp_mixer.py writes to results/.

training_curves   (a) training loss per epoch
                  (b) training accuracy (filled) and test accuracy (open) per epoch
confusion_matrix  share of each true class that is predicted as each class, in percent,
                  on the 10 000 test images after the last epoch
examples          the first 16 test images with the predicted class underneath; a wrong
                  prediction has a coloured frame and the true class in brackets

Reads  results/training_curves.csv, results/confusion_matrix.csv, results/examples.npz
Writes figures/<name>.pdf and figures/<name>.png
Run:   python figures.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import figstyle as fs

HERE = Path(__file__).resolve().parent
RESULTS, OUT = HERE / "results", HERE / "figures"
C_TRAIN, C_TEST = fs.INK, fs.ORANGE


def training_curves():
    curves = pd.read_csv(RESULTS / "training_curves.csv")
    fig, (a, b) = fs.figure(fs.TEXT_WIDTH_MM, 54, ncols=2)

    a.plot(curves.epoch, curves.train_loss, markersize=3.2, **fs.marker(C_TRAIN, "o"))
    a.set_ylim(0, 1.1)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_ylabel("Training loss")

    b.plot(curves.epoch, 100 * curves.train_acc, markersize=3.2, **fs.marker(C_TRAIN, "o"))
    b.plot(curves.epoch, 100 * curves.test_acc, ls="none", markersize=3.6, markeredgewidth=0.9,
           **fs.marker(C_TEST, "o", filled=False))
    b.text(31.4, 100 * curves.train_acc.iloc[-1], "Train", va="center", fontsize=8.5)
    b.text(31.4, 100 * curves.test_acc.iloc[-1], "Test", va="center", fontsize=8.5)
    b.set_ylim(60, 96)
    b.set_yticks([60, 70, 80, 90])
    b.set_ylabel("Accuracy (%)")

    for ax, right in ((a, 31), (b, 37.5)):                  # (b) leaves room for the two labels
        ax.set_xlim(0, right)
        ax.set_xticks([1, 10, 20, 30])
        ax.set_xlabel("Epoch")
    fs.letters((a, b))
    fig.tight_layout(pad=0.4, w_pad=1.4)
    fs.save(fig, OUT / "training_curves")
    last = curves.iloc[-1]
    print(f"after epoch {int(last.epoch)}: loss {last.train_loss:.3f}, "
          f"train acc {last.train_acc:.3f}, test acc {last.test_acc:.3f}")
    print(f"test acc over the last 10 epochs: {curves.test_acc.tail(10).min():.3f} to {curves.test_acc.tail(10).max():.3f}")


def confusion_matrix():
    counts = pd.read_csv(RESULTS / "confusion_matrix.csv", index_col=0)
    share = 100 * counts.div(counts.sum(axis=1), axis=0)     # each row sums to 100%
    names = [name.replace("T-shirt/top", "T-shirt") for name in counts.index]

    fig, ax = fs.figure(104, 96)
    ax.imshow(share, cmap="Greys", vmin=0, vmax=100)
    for row in range(len(names)):
        for column in range(len(names)):
            value = share.iat[row, column]
            if value >= 1.5:                                 # smaller shares are left blank
                ax.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if value > 55 else fs.INK)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(names)
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.tight_layout(pad=0.4)
    fs.save(fig, OUT / "confusion_matrix")
    recall = pd.Series(np.diag(share), index=names).round(1)
    print("share of each class predicted correctly (%):", recall.to_dict())
    off = share.where(~np.eye(len(names), dtype=bool)).stack().sort_values(ascending=False).head(3)
    print("largest confusions (true, predicted, %):", [(t, p, round(v, 1)) for (t, p), v in off.items()])


def examples():
    data = np.load(RESULTS / "examples.npz", allow_pickle=True)
    short = {"T-shirt/top": "T-shirt", "Ankle boot": "Boot"}  # the labels have to fit under a 14 mm image
    names = [short.get(str(name), str(name)) for name in data["classes"]]

    fig, axes = fs.figure(fs.TEXT_WIDTH_MM, 46, nrows=2, ncols=8)
    for ax, image, true, predicted in zip(axes.flat, data["images"], data["true"], data["predicted"]):
        ax.imshow(image, cmap="Greys", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        if predicted == true:
            ax.set_xlabel(names[predicted], fontsize=8.5, labelpad=2)
        else:                                                 # wrong: coloured frame, true class in brackets
            ax.set_xlabel(f"{names[predicted]}\n(is {names[true]})", fontsize=8.5, labelpad=2)
            for spine in ax.spines.values():
                spine.set_edgecolor(C_TEST)
                spine.set_linewidth(1.8)
    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.8)
    fs.save(fig, OUT / "examples")
    print("correct in this sample:", int((data["true"] == data["predicted"]).sum()), "of", len(data["true"]))


if __name__ == "__main__":
    fs.style()
    training_curves()
    confusion_matrix()
    examples()
