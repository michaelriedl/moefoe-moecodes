import json

import numpy as np
import onnxruntime
import pytest
import torch
from moecodes_device.detector import preprocess
from moecodes_device.read import make_read_box
from moecodes_device.reader import (
    apply_crop,
    crop_matrix,
    crop_to_frame,
    ctc_decode,
    strip_input,
    warp_strip,
)

from moecodes.export_reader import export
from moecodes.reader_models import (
    IMAGE_MEAN,
    IMAGE_STD,
    build_corner_model,
    build_recognizer,
)

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def engine(path):
    session = onnxruntime.InferenceSession(str(path))
    name = session.get_inputs()[0].name
    return lambda x: [np.asarray(output)[0] for output in session.run(None, {name: x})]


# The legacy ONNX exporter supports opset 11 for TensorRT 8.2.
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_device_read_matches_the_torch_models(tmp_path):
    corner_dir, reader_dir, out_dir = (tmp_path / n for n in ("c", "r", "out"))
    for folder in (corner_dir, reader_dir, out_dir):
        folder.mkdir()
    corner_info = {
        "input_size": [224, 224],
        "margin": 0.2,
        "image_mean": IMAGE_MEAN,
        "image_std": IMAGE_STD,
    }
    reader_info = {"strip_size": [32, 256], "alphabet": ALPHABET}
    torch.manual_seed(0)
    corner_model = build_corner_model(pretrained=False).eval()
    recognizer = build_recognizer(len(ALPHABET) + 1, (32, 256)).eval()
    torch.save(corner_model.state_dict(), corner_dir / "model.pt")
    torch.save(recognizer.state_dict(), reader_dir / "model.pt")
    (corner_dir / "info.json").write_text(json.dumps(corner_info))
    (reader_dir / "info.json").write_text(json.dumps(reader_info))

    export(corner_dir, reader_dir, out_dir, 11)

    corner_info = json.loads((out_dir / "corners.json").read_text())
    reader_info = json.loads((out_dir / "reader.json").read_text())
    frame = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), np.uint8)
    box = np.array([400.0, 200.0, 700.0, 620.0])
    matrix = crop_matrix(box, corner_info["margin"], 224)
    image = preprocess(apply_crop(frame, matrix, 224), corner_info)
    with torch.no_grad():
        torch_corners = corner_model(torch.from_numpy(image))[0].numpy()
    np.testing.assert_allclose(
        engine(out_dir / "corners.onnx")(image)[0], torch_corners, atol=1e-4
    )
    corners = crop_to_frame(torch_corners.reshape(4, 2) * 224, matrix)
    strip = strip_input(warp_strip(frame, corners, (32, 256)))
    with torch.no_grad():
        probs = recognizer(torch.from_numpy(strip)).softmax(2)[0].numpy()
    np.testing.assert_allclose(
        engine(out_dir / "reader.onnx")(strip)[0], probs, atol=1e-4
    )
    torch_text, torch_probs = ctc_decode(probs, ALPHABET)

    read_box = make_read_box(
        engine(out_dir / "corners.onnx"),
        corner_info,
        engine(out_dir / "reader.onnx"),
        reader_info,
    )
    text, char_probs = read_box(frame, box)
    assert text == torch_text
    np.testing.assert_allclose(char_probs, torch_probs, atol=1e-4)
