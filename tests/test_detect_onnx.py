import detect_onnx
import pytest


def test_main_keeps_a_folder_with_checked_codes(tmp_path):
    checked = tmp_path / "out" / "vid" / "proposed_codes.csv"
    checked.parent.mkdir(parents=True)
    checked.write_text("checked")
    with pytest.raises(FileExistsError):
        detect_onnx.main(tmp_path / "vid.mp4", tmp_path / "out", tmp_path / "export")
    assert checked.read_text() == "checked"
