import json

import numpy as np
import onnxruntime
import pytest
import torch
from moecodes_device.detector import postprocess, preprocess

from moecodes.export import export
from moecodes.model import build_model


# The legacy ONNX exporter supports opset 11 for TensorRT 8.2.
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_device_detector_matches_torchvision(tmp_path):
    torch.manual_seed(0)
    model = build_model().eval()
    export(model, tmp_path, 11)
    info = json.loads((tmp_path / "model.json").read_text())
    anchors_file = np.load(tmp_path / "anchors.npy")
    frame_bgr = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), np.uint8)
    frame = torch.from_numpy(frame_bgr[..., ::-1].copy()).permute(2, 0, 1) / 255
    with torch.no_grad():
        images, _ = model.transform([frame])
        features = list(model.backbone(images.tensors).values())
        head = model.head(features)
        anchors = model.anchor_generator(images, features)
        dets = model.postprocess_detections(head, anchors, images.image_sizes)
        dets = model.transform.postprocess(dets, images.image_sizes, [(720, 1280)])[0]

    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"))
    outputs = session.run(None, {"image": images.tensors.numpy()})
    cls_logits, bbox_regression = (np.asarray(output) for output in outputs)
    np.testing.assert_allclose(anchors_file, anchors[0].numpy())
    # cv2 resizes the uint8 frame and torchvision resizes the float frame.
    np.testing.assert_allclose(
        preprocess(frame_bgr, info), images.tensors.numpy(), atol=0.01
    )
    boxes, scores = postprocess(
        cls_logits[0],
        bbox_regression[0],
        anchors_file,
        info,
        info["score_thresh"],
        (720, 1280),
    )
    assert len(boxes) == len(dets["boxes"]) > 1
    np.testing.assert_allclose(boxes, dets["boxes"].numpy(), atol=1e-3)
    np.testing.assert_allclose(scores, dets["scores"].numpy(), atol=1e-4)
