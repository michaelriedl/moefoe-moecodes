"""Models of the code reader."""

from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

CORNER_WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
# The input normalization of the ImageNet weights.
IMAGE_MEAN = list(CORNER_WEIGHTS.transforms().mean)
IMAGE_STD = list(CORNER_WEIGHTS.transforms().std)
NUM_CORNER_VALUES = 8  # The x and y of 4 corners.


def build_corner_model() -> nn.Module:
    """Build the corner model with ImageNet weights and a new linear head.

    The model takes a normalized `(B, 3, size, size)` crop. It gives `(B, 8)`
    values in [0, 1]: the 4 corners of the code line in reading order, as
    fractions of the crop size.
    """
    model = mobilenet_v3_small(weights=CORNER_WEIGHTS)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, NUM_CORNER_VALUES), nn.Sigmoid()
    )
    return model
