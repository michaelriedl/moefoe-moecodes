import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "detect_onnx", Path(__file__).parents[1] / "scripts" / "detect_onnx.py"
)
assert spec and spec.loader
detect_onnx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detect_onnx)


def test_main_keeps_a_folder_with_checked_codes(tmp_path):
    checked = tmp_path / "out" / "vid" / "proposed_codes.csv"
    checked.parent.mkdir(parents=True)
    checked.write_text("checked")
    with pytest.raises(FileExistsError):
        detect_onnx.main(tmp_path / "vid.mp4", tmp_path / "out", tmp_path / "export")
    assert checked.read_text() == "checked"
