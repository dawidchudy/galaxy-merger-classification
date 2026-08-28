"""The classifier from the merger challenge paper: 3 conv blocks + 2 dense layers."""

import torch.nn as nn

CHANNELS = [128, 128, 128]
KERNELS = [13, 11, 9]
DENSE = [512, 128]
DROPOUT = 0.2


def _block(in_ch, out_ch, kernel):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel),
        nn.ReLU(),
        nn.BatchNorm2d(out_ch),
        nn.MaxPool2d(2),
        nn.Dropout(DROPOUT),
    )


class MergerCNN(nn.Module):
    """Three convolution blocks then two dense layers, one score out.

    Architecture and hyperparameters follow the merger-challenge paper, so the
    numbers are comparable with the published ones.
    """

    def __init__(self, image_size=128, channels=CHANNELS, kernels=KERNELS, dense=DENSE):
        super().__init__()
        size = image_size
        layers = []
        in_ch = 1
        for out_ch, k in zip(channels, kernels):
            layers.append(_block(in_ch, out_ch, k))
            size = (size - (k - 1)) // 2
            in_ch = out_ch
        self.features = nn.Sequential(*layers)

        head = [nn.Flatten()]
        units_prev = in_ch * size * size
        for units in dense:
            head += [nn.Linear(units_prev, units), nn.ReLU(), nn.BatchNorm1d(units), nn.Dropout(DROPOUT)]
            units_prev = units
        head += [nn.Linear(units_prev, 1), nn.Sigmoid()]
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        """One batch of (N, 1, 128, 128) images to (N, 1) merger scores."""
        return self.classifier(self.features(x))
