# MLP-Mixer on Fashion-MNIST

Coursework for the deep learning module (ECS659) of my MSc in Data Science at Queen Mary University of London, 2022.

The task was to build an image classifier in the style of the [MLP-Mixer](https://arxiv.org/abs/2105.01601): no convolutions beyond cutting the image into patches, no attention, just small fully connected layers that mix information across patches and across channels. The whole model is a list of layers handed to `nn.Sequential`.

## Result

| Run | Train accuracy | Test accuracy |
|---|---|---|
| As submitted in 2022 (GPU) | 93.4% | 86.5% |
| Rerun after tidying, November 2026 (CPU) | 93.6% | 88.3% |

Settings: 4×4 patches, 3 blocks, 20 channels, MLP width 160, SGD with learning rate 0.05, batch size 256, 30 epochs.

<img src="training_curves.png" width="720">

*Training curves of the rerun. (a) Training loss. (b) Training accuracy (line) and test accuracy after each epoch (circles). The first few points of the first epoch are off the scale in both panels (the loss starts near 2, the accuracy near 40%).*

There is no fixed seed, so runs differ. Over the last ten epochs of this run the test accuracy moved between 83.8% and 88.3%, and another rerun finished at 87.0%, so the difference from the submitted 86.5% is within the noise. The gap between training and test accuracy shows that the model overfits somewhat.

## How it differs from the paper

The model follows the coursework brief, which is a simplified version of the paper's architecture:

- no skip connections around the two MLPs in each block
- ReLU instead of GELU
- no layer normalisation before the classifier

The stem is the same as in the paper. A convolution with stride equal to its kernel size is a linear layer applied to each patch.

## Files

- `mlp_mixer.ipynb`: the model and the training run, with outputs. Its last cell saves the curves to `training_curves.csv`.
- `plot_training.py` and `figstyle.py`: redraw the figure above from that file.
- `my_utils.py`: helper functions from the [d2l](https://d2l.ai) textbook. I changed two things: `train_ch6` takes the optimiser and the loss as arguments, and the plotting set-up uses `matplotlib_inline`, because the IPython call it used in 2022 has since been removed.
- `Script_Description.pdf`: the write-up I handed in with the code.

I tidied the notebook in 2026 (comments, names, one cell per step). The model, the settings and the training loop are the ones I submitted.

## Running it

```
pip install torch torchvision matplotlib pandas requests jupyter
jupyter notebook mlp_mixer.ipynb
```

Fashion-MNIST downloads itself into `../data` on the first run. Thirty epochs take about a quarter of an hour on a laptop CPU.
