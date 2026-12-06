# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "paddleocr",
#     "paddlepaddle",
#     "paddle2onnx",
#     "packaging",
#     "setuptools",
#     "onnxsim",
#     "ml-dtypes",
#     "onnxruntime",
#     "pyyaml",
# ]
# ///
"""Export the PP-OCRv5 mobile text detector and recognizer to ONNX for the Nano.

The ONNX files have opset 11 and fixed input shapes, for TensorRT 8.2. PaddleOCR
downloads the models to `~/.paddlex/official_models`. The numbers are the input
sizes `det_size` and `rec_size` of `device/config.json`.

Usage:
    uv run --script scripts/export_paddleocr.py <export_dir> 320 48 320
"""

import sys
from pathlib import Path

import onnx
import paddle2onnx  # ty: ignore[import-not-found]
import yaml
from onnxsim import simplify  # ty: ignore[import-not-found]

MODELS_DIR = Path.home() / ".paddlex" / "official_models"
DET_MODEL = "PP-OCRv5_mobile_det"
REC_MODEL = "PP-OCRv5_mobile_rec"
# TensorRT 8.2 supports opset 11.
OPSET = 11


def export(model_dir: Path, path: Path, shape: list[int]) -> None:
    """Export one Paddle model to ONNX with a fixed input shape."""
    paddle2onnx.export(
        str(model_dir / "inference.json"),
        str(model_dir / "inference.pdiparams"),
        str(path),
        opset_version=OPSET,
        auto_upgrade_opset=False,
    )
    model = onnx.load(str(path))
    model, ok = simplify(
        model, overwrite_input_shapes={model.graph.input[0].name: shape}
    )
    if not ok:
        raise RuntimeError(f"onnxsim cannot check {path}.")
    onnx.save(model, str(path))


def main(export_dir: Path, det_size: int, rec_height: int, rec_width: int) -> None:
    """Write `det.onnx`, `rec.onnx` and `rec_keys.txt` to the export folder."""
    from paddleocr import TextDetection, TextRecognition  # ty: ignore[import-not-found]

    # Each model downloads to `MODELS_DIR` when it does not exist there.
    TextDetection(model_name=DET_MODEL, enable_mkldnn=False)
    TextRecognition(model_name=REC_MODEL, enable_mkldnn=False)
    export_dir.mkdir(parents=True, exist_ok=True)
    export(
        MODELS_DIR / DET_MODEL,
        export_dir / "det.onnx",
        [1, 3, det_size, det_size],
    )
    rec_dir = MODELS_DIR / REC_MODEL
    export(rec_dir, export_dir / "rec.onnx", [1, 3, rec_height, rec_width])
    info = yaml.safe_load((rec_dir / "inference.yml").read_text(encoding="utf-8"))
    # PaddleOCR adds the space as the last class.
    keys = info["PostProcess"]["character_dict"] + [" "]
    (export_dir / "rec_keys.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *(int(v) for v in sys.argv[2:5]))
