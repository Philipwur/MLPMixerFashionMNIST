"""MLP-Mixer on Fashion-MNIST.

Deep learning coursework (ECS659, Queen Mary University of London, 2022).

The model is a simplified MLP-Mixer, built as the coursework brief describes it:
  1. Stem: one convolution with stride equal to its kernel size cuts the image into
     non-overlapping patches.
  2. Backbone: N_blocks blocks. Each block has two small MLPs, one that mixes across patches
     and one that mixes across channels.
  3. Classifier: average over the patches, then one linear layer to the 10 classes.
The layers are collected in a list and handed to nn.Sequential.

Run:    python mlp_mixer.py        (about 10 minutes on a laptop CPU)
Writes: results/training_curves.csv, results/confusion_matrix.csv, results/examples.npz
        figures.py draws the figures of the README from these.
"""

## Imports
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


## Hyperparameters
batch_size, lr, num_epochs = 256, 0.05, 30

input_dim, output_dim = 28, 10   # images are 28x28, there are 10 classes
patch_size = 4                   # K: the image is cut into K x K patches
N_blocks = 3                     # number of blocks in the backbone
hidden_dim = 20                  # channels per patch coming out of the stem
mlp_dim = 160                    # width of the hidden layer in each MLP

# The patches only tile the image without overlap if K divides the image size.
assert input_dim % patch_size == 0
n_patches = (input_dim // patch_size) ** 2


## Data
train_set = datasets.FashionMNIST("data", train=True, download=True, transform=transforms.ToTensor())
test_set = datasets.FashionMNIST("data", train=False, download=True, transform=transforms.ToTensor())
train_iter = DataLoader(train_set, batch_size, shuffle=True)
test_iter = DataLoader(test_set, batch_size, shuffle=False)


## Two small helper layers
# nn.Sequential can only chain modules, so the transpose and the mean are wrapped as modules.
class Transpose(nn.Module):
    # swaps the patch axis and the channel axis, so that nn.Linear acts on the other one
    def forward(self, x):
        return torch.transpose(x, -1, -2)


class MeanOverPatches(nn.Module):
    def forward(self, x):
        return torch.mean(x, dim=1)


## Stem
# Kernel size and stride are equal, so no two patches overlap. After the convolution the
# patches are flattened into one axis and moved in front of the channels.
modules = [
    nn.Conv2d(in_channels=1, out_channels=hidden_dim, kernel_size=patch_size, stride=patch_size),
    nn.Flatten(2),     # (batch, hidden_dim, n_patches)
    Transpose(),       # (batch, n_patches, hidden_dim)
]


## Backbone
# Each block appends two Linear - ReLU - Linear MLPs. The first works along the patch axis,
# which is why the data is transposed before and after it. The second works along the channels.
for i in range(N_blocks):
    # MLP 1: mixes information between patches
    modules.append(nn.LayerNorm(hidden_dim))
    modules.append(Transpose())
    modules.append(nn.Linear(n_patches, mlp_dim))
    modules.append(nn.ReLU())
    modules.append(nn.Linear(mlp_dim, n_patches))
    modules.append(Transpose())

    # MLP 2: mixes information between channels
    modules.append(nn.LayerNorm(hidden_dim))
    modules.append(nn.Linear(hidden_dim, mlp_dim))
    modules.append(nn.ReLU())
    modules.append(nn.Linear(mlp_dim, hidden_dim))


## Classifier
modules.append(MeanOverPatches())
modules.append(nn.Linear(hidden_dim, output_dim))

net = nn.Sequential(*modules)
print(net)


## Training
# Xavier initialisation, stochastic gradient descent and a cross-entropy loss. The submitted
# version called the training loop of the d2l textbook, which does the same steps.
def init_weights(m):
    if type(m) == nn.Linear or type(m) == nn.Conv2d:
        nn.init.xavier_uniform_(m.weight)


net.apply(init_weights)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net.to(device)
print("training on", device)

optimizer = torch.optim.SGD(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss()

history = []
for epoch in range(1, num_epochs + 1):
    net.train()
    loss_sum, n_correct, n_seen = 0.0, 0, 0
    for X, y in train_iter:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        y_hat = net(X)
        l = loss(y_hat, y)
        l.backward()
        optimizer.step()
        loss_sum += l.item() * len(y)
        n_correct += (y_hat.argmax(dim=1) == y).sum().item()
        n_seen += len(y)

    # accuracy on the test set after every epoch
    net.eval()
    predictions = []
    with torch.no_grad():
        for X, y in test_iter:
            predictions.append(net(X.to(device)).argmax(dim=1).cpu())
    predictions = torch.cat(predictions)
    test_acc = (predictions == test_set.targets).float().mean().item()

    history.append({"epoch": epoch, "train_loss": loss_sum / n_seen,
                    "train_acc": n_correct / n_seen, "test_acc": test_acc})
    print(f"epoch {epoch:2d}: loss {loss_sum / n_seen:.3f}, "
          f"train acc {n_correct / n_seen:.3f}, test acc {test_acc:.3f}")


## Results for the figures
# predictions now holds the test-set predictions of the final epoch
results = Path("results")
results.mkdir(exist_ok=True)

pd.DataFrame(history).to_csv(results / "training_curves.csv", index=False)

classes = test_set.classes
confusion = pd.crosstab(test_set.targets.numpy(), predictions.numpy())
confusion.index, confusion.columns = classes, classes
confusion.to_csv(results / "confusion_matrix.csv")        # rows: true class, columns: predicted

# the first 16 test images with their true and predicted class
np.savez(results / "examples.npz", images=test_set.data[:16].numpy(),
         true=test_set.targets[:16].numpy(), predicted=predictions[:16].numpy(), classes=classes)
