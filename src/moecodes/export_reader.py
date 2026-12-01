"""Entry point for the ONNX export of the code reader for the Jetson Nano."""

import json
import logging
import shutil
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn

from moecodes.config import ReaderExportConfig
from moecodes.reader_models import Recognizer, build_corner_model

log = logging.getLogger(__name__)


class RecognizerProbs(nn.Module):
    """The recognizer with class probabilities as output, for batch size 1."""

    def __init__(self, model: Recognizer) -> None:
        """Initialize the module with a trained recognizer."""
        super().__init__()
        self.model = model
        # Constant zero states for 2 directions and batch size 1. Without them, the
        # exported graph makes the states with Shape, Gather and Expand.
        self.register_buffer("state", torch.zeros(2, 1, model.lstm.hidden_size))

    def forward(self, strip: Tensor) -> Tensor:
        """Return the class probabilities `(1, T, num_classes)` of a strip."""
        features = self.model.cnn(strip).flatten(1, 2).permute(0, 2, 1)
        state = self.get_buffer("state")
        outputs = self.model.lstm(features, (state, state))[0]
        return self.model.head(outputs).softmax(2)


def export(corner_dir: Path, reader_dir: Path, out_dir: Path, opset: int) -> None:
    """Write the files that the device needs to run the code reader.

    Args:
        corner_dir: Output folder of the corner model training.
        reader_dir: Output folder of the recognizer training.
        out_dir: Folder for `corners.onnx`, `corners.json`, `reader.onnx` and
            `reader.json`.
        opset: ONNX opset version.
    """
    corner_info = json.loads((corner_dir / "info.json").read_text())
    corner_model = build_corner_model(pretrained=False)
    corner_model.load_state_dict(
        torch.load(corner_dir / "model.pt", map_location="cpu")
    )
    torch.onnx.export(
        corner_model.eval(),
        (torch.zeros(1, 3, *corner_info["input_size"]),),
        str(out_dir / "corners.onnx"),
        opset_version=opset,
        input_names=["image"],
        output_names=["corners"],
        dynamo=False,
    )
    shutil.copyfile(corner_dir / "info.json", out_dir / "corners.json")

    reader_info = json.loads((reader_dir / "info.json").read_text())
    strip_size = tuple(reader_info["strip_size"])
    recognizer = Recognizer(len(reader_info["alphabet"]) + 1, strip_size)
    recognizer.load_state_dict(torch.load(reader_dir / "model.pt", map_location="cpu"))
    torch.onnx.export(
        RecognizerProbs(recognizer).eval(),
        (torch.zeros(1, 1, *strip_size),),
        str(out_dir / "reader.onnx"),
        opset_version=opset,
        input_names=["strip"],
        output_names=["probs"],
        dynamo=False,
    )
    shutil.copyfile(reader_dir / "info.json", out_dir / "reader.json")


@hydra.main(version_base=None, config_path="configs", config_name="export_reader")
def main(cfg: DictConfig) -> None:
    """Export the trained code reader to the Hydra output folder."""
    config = ReaderExportConfig.model_validate(
        OmegaConf.to_container(cfg, resolve=True)
    )
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    export(config.corner_dir, config.reader_dir, out_dir, config.opset)
    log.info("Saved the export files to %s", out_dir)


if __name__ == "__main__":
    main()
