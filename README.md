# MLP-Mixer on Fashion-MNIST

Coursework for the deep learning module (ECS659) of my MSc at Queen Mary University of London, 2022.

The task was to build an image classifier in the style of the [MLP-Mixer](https://arxiv.org/abs/2105.01601). The image is cut into patches, and small fully connected layers then mix information across the patches and across the channels. There is no convolution apart from the one that cuts the patches, and no attention. The whole model is a list of layers handed to `nn.Sequential`, in one script, [`mlp_mixer.py`](mlp_mixer.py).

## Result

| Run | Train accuracy | Test accuracy |
|---|---|---|
| As submitted in 2022 (GPU) | 93.4% | 86.5% |
| Rerun of this script, November 2026 (CPU) | 93.6% | 86.9% |

Settings: 4×4 patches, 3 blocks, 20 channels, MLP width 160, SGD with learning rate 0.05, batch size 256, 30 epochs.

<img src="figures/training_curves.png" width="720">

*Figure 1. (a) Training loss per epoch. (b) Training accuracy (filled) and test accuracy (open) per epoch.*

The test accuracy is noisy from one epoch to the next. Over the last ten epochs of this run it was between 82.4% and 87.2%, and there is no fixed seed, so I would not read anything into the 0.4 points between the two runs in the table. Training accuracy keeps rising while test accuracy levels off after about ten epochs, which means the model overfits.

<img src="figures/confusion_matrix.png" width="560">

*Figure 2. Share of each true class that is predicted as each class, in percent, on the 10 000 test images after the last epoch. Each row adds up to 100. Shares below 1.5% are left blank.*

Most of the errors are among the upper-body garments. Only 55% of shirts are recognised, and the rest are mainly called coats (17%) or T-shirts (15%). Pullovers are called coats 23% of the time. Trousers, bags, sandals and ankle boots are all above 95%.

<img src="figures/examples.png" width="720">

*Figure 3. The first 16 images of the test set with the predicted class underneath. A wrong prediction has a coloured frame and the true class in brackets. "Boot" stands for ankle boot.*

## How it differs from the paper

The model follows the coursework brief, which is a simplified version of the paper's architecture:

- no skip connections around the two MLPs in each block
- ReLU instead of GELU
- no layer normalisation before the classifier

The stem is the same as in the paper. A convolution with stride equal to its kernel size is a linear layer applied to each patch.

## Files

- `mlp_mixer.py`: data, model and training in one script, in sections marked with `##`. It saves its results to `results/`.
- `figures.py` and `figstyle.py`: draw the three figures above from `results/`.
- `Script_Description.pdf`: the write-up I handed in with the code in 2022.

The version I submitted was a notebook that called the training loop of the [d2l](https://d2l.ai) textbook. In 2026 I turned it into this script and wrote the same training steps out (Xavier initialisation, SGD, cross-entropy loss), so that it runs without the textbook's helper file. The model and the settings are the ones I submitted.

## Running it

```
pip install torch torchvision pandas matplotlib
python mlp_mixer.py
python figures.py
```

Fashion-MNIST downloads itself into `data/` on the first run. Thirty epochs take about ten minutes on a laptop CPU.
