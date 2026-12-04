"""Models of the code reader."""

from torch import Tensor, nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

CORNER_WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
# The input normalization of the ImageNet weights.
IMAGE_MEAN = list(CORNER_WEIGHTS.transforms().mean)
IMAGE_STD = list(CORNER_WEIGHTS.transforms().std)
NUM_CORNER_VALUES = 8  # The x and y of 4 corners.

# The CNN of the recognizer halves the strip height 4 times and the width 2 times.
RECOGNIZER_CHANNELS = (32, 64, 128, 128)
RECOGNIZER_POOLS = ((2, 2), (2, 2), (2, 1), (2, 1))
LSTM_HIDDEN = 128


def build_corner_model(pretrained: bool = True) -> nn.Module:
    """Build the corner model with a new linear head.

    The model takes a normalized `(B, 3, size, size)` crop. It gives `(B, 8)`
    values in [0, 1]: the 4 corners of the code line in reading order, as
    fractions of the crop size.

    Args:
        pretrained: If true, load the ImageNet weights. Else, keep random weights.
    """
    model = mobilenet_v3_small(weights=CORNER_WEIGHTS if pretrained else None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, NUM_CORNER_VALUES), nn.Sigmoid()
    )
    return model


class Recognizer(nn.Module):
    """CRNN: a CNN, then a bidirectional LSTM over the strip width."""

    def __init__(self, num_classes: int, strip_size: tuple[int, int]) -> None:
        """Initialize the layers.

        Args:
            num_classes: Number of classes, with the CTC blank.
            strip_size: Strip `(height, width)`. The height must be a multiple
                of 16.
        """
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 1
        for channels, pool in zip(RECOGNIZER_CHANNELS, RECOGNIZER_POOLS, strict=True):
            layers += [
                nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(pool),
            ]
            in_channels = channels
        self.cnn = nn.Sequential(*layers)
        height = strip_size[0]
        for pool_height, _ in RECOGNIZER_POOLS:
            height //= pool_height
        self.lstm = nn.LSTM(
            in_channels * height, LSTM_HIDDEN, batch_first=True, bidirectional=True
        )
        self.head = nn.Linear(2 * LSTM_HIDDEN, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        """Compute the logits `(B, T, num_classes)` of a `(B, 1, h, w)` strip.

        One time step is a column of 4 strip pixels.
        """
        features = self.cnn(x).flatten(1, 2).permute(0, 2, 1)
        return self.head(self.lstm(features)[0])


def build_recognizer(num_classes: int, strip_size: tuple[int, int]) -> nn.Module:
    """Build the recognizer of the code line.

    Args:
        num_classes: Number of classes, with the CTC blank at index 0.
        strip_size: Strip `(height, width)`. The height must be a multiple of 16.
    """
    return Recognizer(num_classes, strip_size)
