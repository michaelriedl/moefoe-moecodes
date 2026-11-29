# Jetson Nano Code Card Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python 3.6 program for the Jetson Nano 2GB. It takes a YouTube URL (or a video file) and writes the frames with a code card and a `detections.csv` with sightings.

**Architecture:** On the workstation, `moecodes.export` writes `model.onnx` (backbone and head only), `anchors.npy` and `model.json`. On the Nano, `trtexec --fp16` builds the engine. The `device/moecodes_device` package downloads with the yt-dlp binary, decodes with GStreamer, runs the TensorRT engine and does the SSD post-processing in NumPy. Then it groups the positive frames into sightings and writes the JPEG files and the CSV.

**Tech Stack:** Workstation: torch, torchvision, onnx, onnxruntime, Hydra and Pydantic. Device: Python 3.6, NumPy, OpenCV (JetPack build with GStreamer), TensorRT 8.2, PyCUDA, and the yt-dlp `linux_aarch64` binary.

**Spec:** `docs/superpowers/specs/2026-11-29-jetson-deployment-design.md`

## Global Constraints

- Device code (`device/`) must run on Python 3.6. Do not use dataclasses, `from __future__ import annotations`, the walrus operator, `subprocess.run(text=...)` or `capture_output`, or built-in generics such as `list[int]`. Use the `typing` names.
- Device code imports only the standard library, `numpy`, `cv2`, `tensorrt` and `pycuda`. It never imports `moecodes`, `hydra` or `pydantic`.
- No magic numbers. Put the tunable values in `device/config.json` or in the Hydra YAML. Give each fixed value a comment.
- Every video goes through the same code path. Do not add special cases for some videos.
- Write all prose (docstrings, comments, README, commit messages) in ASD-STE100 Simplified Technical English, as `CLAUDE.md` requires. Use Google docstrings.
- The video format selector is `bv*[height<=<max_height>][vcodec^=avc1]` with the sort `-S res,fps`, and `max_height` is 720.
- ONNX: a static input `image` with the shape `1x3x320x320`, opset 11, and the outputs `cls_logits` `(1, N, 2)` and `bbox_regression` `(1, N, 4)`.
- `detections.csv` has the columns `video_id,sighting,frame,time_s,x1,y1,x2,y2,score`, in this order.
- Work on the branch `jetson-deployment`. Do not push to `main`.

## Review Focus

1. A video without an H.264 stream at or below `max_height`: yt-dlp exits with an error. The program must stop with that error, and it must not continue with no file. Test: `test_download_fails_when_ytdlp_fails` (Task 4).
2. A capture that does not open (a wrong path, or no `nvv4l2decoder`): OpenCV then reads zero frames, and the output looks like "no code cards". The program must raise an error. Test: `test_run_raises_when_video_does_not_open` (Task 3).
3. A video with no code card: the program must write a CSV with only the header row and an empty `frames/` folder. Test: `test_run_without_code_cards_writes_header_only` (Task 3).
4. A second run on the same video: frames of the first run must not stay in the output. Test: `test_run_replaces_earlier_output` (Task 3).
5. Two code cards in one frame: the CSV gets two rows with the same frame and sighting, and the program writes one JPEG file. Test: `test_run_writes_one_row_per_box` (Task 3).

---

### Task 1: Device package skeleton and NumPy detector functions

**Files:**
- Create: `device/moecodes_device/__init__.py` (a docstring only)
- Create: `device/moecodes_device/detector.py`
- Create: `device/tests/test_detector.py`
- Create: `device/ruff.toml`
- Modify: `pyproject.toml` (pytest, ruff and ty settings)
- Modify: `.github/workflows/ci.yml` (a Python 3.6 job)
- Add: the spec and this plan (they are not committed yet)

**Interfaces:**
- Produces (in `moecodes_device.detector`):
  - `preprocess(frame: np.ndarray, info: dict) -> np.ndarray`: the BGR `uint8` frame `(H, W, 3)` becomes a `float32` array `(1, 3, h, w)`, where `[h, w] = info["input_size"]`.
  - `nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray`: the indices of the kept boxes, highest score first.
  - `postprocess(cls_logits: np.ndarray, bbox_regression: np.ndarray, anchors: np.ndarray, info: dict, score_threshold: float, frame_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]`: it takes `cls_logits` `(N, 2)`, `bbox_regression` `(N, 4)`, `anchors` `(N, 4)` (`xyxy` in input pixels) and `frame_size` `(height, width)`. It returns the boxes `(K, 4)` in `xyxy` frame pixels and the scores `(K,)`.
- `info` (from `model.json`, written in Task 2) has these keys: `input_size` `[h, w]`, `image_mean`, `image_std`, `box_coder_weights` (4 floats), `bbox_xform_clip`, `score_thresh`, `nms_thresh`, `topk_candidates`, `detections_per_img`.

- [ ] **Step 1: Create the branch and commit the spec and the plan**

```bash
git switch -c jetson-deployment
git add docs/superpowers
git commit -m "Add the design and the plan for the Jetson Nano pipeline"
```

- [ ] **Step 2: Configure the tools for `device/`**
  - `pyproject.toml`: in `[tool.pytest.ini_options]`, set `testpaths = ["tests", "device/tests"]` and `pythonpath = ["device"]`.
  - `pyproject.toml`: change the per-file ignore `"tests/**"` to `"**/tests/**"`.
  - `pyproject.toml`: exclude `device/` from ty with `[tool.ty.src] exclude = ["device/"]`. The device imports `tensorrt` and `pycuda`, which the workstation does not have. If ty 0.0.112 uses another key, use the key from `uv run ty check --help`.
  - `device/ruff.toml`: `extend = "../pyproject.toml"` and `target-version = "py37"`. This is the lowest target that ruff supports. The CI job finds Python 3.6 syntax errors.
  - CI: add a job `device-py36` with `container: python:3.6-slim`. The job does `pip install numpy==1.19.5 opencv-python-headless==4.5.5.64 pytest==7.0.1`, then `python -m pytest device/tests`.

- [ ] **Step 3: Write the failing tests in `device/tests/test_detector.py`**

```python
INFO = {"input_size": [4, 6], "image_mean": [0.5] * 3, "image_std": [0.5] * 3}

def test_preprocess_converts_bgr_to_normalized_rgb():
    frame = np.zeros((8, 12, 3), np.uint8)
    frame[..., 0] = 255  # Blue in BGR order.
    x = preprocess(frame, INFO)
    assert x.shape == (1, 3, 4, 6) and x.dtype == np.float32
    assert np.allclose(x[0, 2], 1.0) and np.allclose(x[0, 0], -1.0)

def test_nms_removes_overlapping_lower_score_box():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], np.float32)
    scores = np.array([0.6, 0.9, 0.5], np.float32)
    assert nms(boxes, scores, 0.5).tolist() == [1, 2]
```

- [ ] **Step 4: Run the tests and make sure they fail**

Run: `uv run pytest device/tests -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'moecodes_device'` (or with an ImportError).

- [ ] **Step 5: Implement `preprocess`, `nms` and `postprocess` in `detector.py`**
  - `preprocess`: BGR to RGB, then `cv2.resize` to `(w, h)` with `cv2.INTER_LINEAR`. Divide by 255. Normalize with `image_mean` and `image_std`. Change the layout to `(1, 3, h, w)`.
  - `postprocess` must copy `SSD.postprocess_detections` and `GeneralizedRCNNTransform.postprocess` from torchvision 0.29 for one image and one foreground class (label 1), in this order:
    1. Softmax over the last axis, then take the column 1 scores.
    2. Decode the boxes as `BoxCoder.decode_single` does. Use the `box_coder_weights` and clamp `dw` and `dh` to `bbox_xform_clip`.
    3. Clip the boxes to `input_size`.
    4. Keep the scores `> score_threshold`, then the top `topk_candidates`.
    5. `nms` with `nms_thresh`, then keep the first `detections_per_img`.
    6. Scale x by `frame_w / input_w` and y by `frame_h / input_h`.
  - `nms`: greedy NMS in score order. Suppress a box when its IoU with a kept box is `> iou_threshold`, as `torchvision.ops.nms` does.

- [ ] **Step 6: Run the tests and the linters**

Run: `uv run pytest device/tests -v && uv run ruff check && uv run ruff format --check && uv run --extra cpu ty check`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .github/workflows/ci.yml device
git commit -m "Add the NumPy pre-processing and SSD post-processing for the device"
```

### Task 2: ONNX export on the workstation

**Files:**
- Create: `src/moecodes/export.py`
- Create: `src/moecodes/configs/export.yaml`
- Modify: `src/moecodes/config.py` (add `ExportConfig`)
- Modify: `pyproject.toml` (add `onnx` and `onnxruntime` to the `cpu` and `cu132` extras), `uv.lock`
- Create: `tests/test_export.py`
- Modify: `tests/test_config.py` (the export config loads, if the file has one test for each config)

**Interfaces:**
- Consumes: `moecodes.detection.build_model`, and `moecodes_device.detector.postprocess` (Task 1).
- Produces: `export(model: nn.Module, out_dir: Path, opset: int) -> None`. It writes `out_dir/model.onnx`, `out_dir/anchors.npy` (`float32`, `(N, 4)`) and `out_dir/model.json` with the `info` keys of Task 1.
- `export.yaml`: `weights: ???` and `opset: 11` (with a comment: the highest opset that TensorRT 8.2 supports well for this model). `ExportConfig(weights: Path, opset: PositiveInt)`, with `extra="forbid"` and `frozen=True`.
- The Hydra `main` loads the weights into `build_model()` and calls `export` with the Hydra output folder, as `train.py` does.

- [ ] **Step 1: Write the failing test `test_device_postprocess_matches_torchvision` in `tests/test_export.py`**

```python
def test_device_postprocess_matches_torchvision(tmp_path):
    model = build_model().eval()
    export(model, tmp_path, 11)
    info = json.loads((tmp_path / "model.json").read_text())
    frame = torch.rand(3, 720, 1280)
    with torch.no_grad():
        images, _ = model.transform([frame])
        features = list(model.backbone(images.tensors).values())
        head = model.head(features)
        anchors = model.anchor_generator(images, features)
        dets = model.postprocess_detections(head, anchors, images.image_sizes)
        dets = model.transform.postprocess(dets, images.image_sizes, [(720, 1280)])[0]
    session = onnxruntime.InferenceSession(str(tmp_path / "model.onnx"))
    cls_logits, bbox_regression = session.run(None, {"image": images.tensors.numpy()})
    np.testing.assert_allclose(np.load(tmp_path / "anchors.npy"), anchors[0].numpy())
    boxes, scores = postprocess(
        cls_logits[0], bbox_regression[0], np.load(tmp_path / "anchors.npy"),
        info, info["score_thresh"], (720, 1280),
    )
    np.testing.assert_allclose(boxes, dets["boxes"].numpy(), atol=1e-3)
    np.testing.assert_allclose(scores, dets["scores"].numpy(), atol=1e-4)
```

The new class head has random weights. So most anchors have a score near 0.5, and the test runs the top-k, NMS and `detections_per_img` steps with many boxes.

- [ ] **Step 2: Run the test and make sure it fails**

Run: `uv run --extra cu132 pytest tests/test_export.py -v`
Expected: FAIL with an ImportError for `moecodes.export`.

- [ ] **Step 3: Add the dependencies and implement `export`**
  - Run `uv add --optional cpu onnx onnxruntime` and `uv add --optional cu132 onnx onnxruntime`.
  - Implement `export`. A small `nn.Module` wrapper returns `model.head(list(model.backbone(x).values()))` as `(cls_logits, bbox_regression)`.
  - Call `torch.onnx.export(..., opset_version=opset, input_names=["image"], output_names=["cls_logits", "bbox_regression"], dynamo=False)`.
  - Compute the anchors with `model.anchor_generator` on an `ImageList` with one zero image of size `model.transform.fixed_size`.
  - Read all `info` values from the model: `transform.fixed_size`, `transform.image_mean`, `transform.image_std`, `box_coder.weights`, `box_coder.bbox_xform_clip`, `score_thresh`, `nms_thresh`, `topk_candidates` and `detections_per_img`. Do not write them as literals.

- [ ] **Step 4: Run the tests and make sure they pass**

Run: `uv run --extra cu132 pytest -v && uv run ruff check && uv run --extra cpu ty check`
Expected: all pass.

- [ ] **Step 5: Export the real model as a manual check**

Run: `uv run python -m moecodes.export weights=$PWD/outputs/v3-stratified/model.pt`
Expected: the Hydra output folder has `model.onnx` (about 9 MB), `anchors.npy` and `model.json`.

- [ ] **Step 6: Commit**

```bash
git add src tests pyproject.toml uv.lock
git commit -m "Export the detector to ONNX with the anchors and the post-processing values"
```

### Task 3: Sightings and the pipeline loop

**Files:**
- Create: `device/moecodes_device/sightings.py`
- Create: `device/moecodes_device/pipeline.py`
- Create: `device/config.json`
- Create: `device/tests/test_sightings.py`, `device/tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `group_sightings(times: List[float], max_gap_seconds: float) -> List[int]`: the sighting number of each positive frame time, in video order. A time difference `> max_gap_seconds` between two positive frames starts a new sighting.
  - `open_capture(path: Path, pipeline: str) -> cv2.VideoCapture`: if `pipeline` is not empty, it opens `pipeline.format(path=path)` with `cv2.CAP_GSTREAMER`, and otherwise it opens the path. It raises `OSError` if the capture does not open.
  - `run(video_path: Path, out_dir: Path, detect: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]], config: dict) -> Path`: it returns the CSV path. `detect` returns the boxes `(K, 4)` and the scores `(K,)` of the boxes that pass the threshold.
- `config.json` keys used here: `capture_pipeline`, `max_gap_seconds` (0.1), `jpeg_quality` (95). For the Nano, the `capture_pipeline` default is `filesrc location={path} ! qtdemux ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink`.
- `run` behavior:
  - `video_id = video_path.stem`, and the output goes to `out_dir/video_id/`. `run` first deletes this folder, then makes it again with `frames/`.
  - `time_s = frame / fps`, with `fps` from `CAP_PROP_FPS`. `run` raises `ValueError` if `fps <= 0`.
  - `run` writes one JPEG file `frames/<video_id>_<frame:06d>.jpg` for each positive frame, and one CSV row for each box.
  - At the end, it logs the frame count, the processing speed in frames per second, and the sighting count.

- [ ] **Step 1: Write the failing tests**

`test_sightings.py`:

```python
def test_group_sightings_splits_at_gaps_longer_than_max_gap():
    times = [0.0, 1 / 60, 2 / 60, 0.5, 0.5 + 1 / 60]
    assert group_sightings(times, 0.1) == [0, 0, 0, 1, 1]

def test_group_sightings_keeps_gap_equal_to_max_gap():
    assert group_sightings([0.0, 0.1], 0.1) == [0, 0]
```

`test_pipeline.py` uses a helper that writes a 20-frame, 30 fps, 64x48 MJPG `.avi` file to `tmp_path`. It also uses a fake `detect` that counts its calls and returns a box for selected call numbers. Set `CONFIG = {"capture_pipeline": "", "max_gap_seconds": 0.1, "jpeg_quality": 95}`.

```python
def test_run_writes_frames_and_sightings(tmp_path):
    # positives at frames 2, 3, 4 and 10; the gap 4 -> 10 is 0.2 s
    rows = read_csv(run(video, tmp_path / "out", fake_detect({2, 3, 4, 10}), CONFIG))
    assert [(r["frame"], r["sighting"]) for r in rows] == [("2", "0"), ("3", "0"), ("4", "0"), ("10", "1")]
    assert float(rows[3]["time_s"]) == pytest.approx(10 / 30)
    assert sorted(p.name for p in (tmp_path / "out/clip/frames").iterdir()) == [
        "clip_000002.jpg", "clip_000003.jpg", "clip_000004.jpg", "clip_000010.jpg"]

def test_run_writes_one_row_per_box(tmp_path): ...  # 2 boxes on frame 5 -> 2 rows, 1 JPEG
def test_run_without_code_cards_writes_header_only(tmp_path): ...  # CSV == header line only
def test_run_replaces_earlier_output(tmp_path): ...  # run {2}, then run {7} -> only clip_000007.jpg
def test_run_raises_when_video_does_not_open(tmp_path):
    with pytest.raises(OSError):
        run(tmp_path / "missing.avi", tmp_path / "out", fake_detect(set()), CONFIG)
```

- [ ] **Step 2: Run the tests and make sure they fail**

Run: `uv run pytest device/tests -v`
Expected: the new tests FAIL with an ImportError.

- [ ] **Step 3: Implement `group_sightings`, `open_capture` and `run`, and write `config.json`**

`config.json` holds all device values: `max_height` 720, `score_threshold` 0.5, `max_gap_seconds` 0.1, `jpeg_quality` 95, `capture_pipeline` (above), `ytdlp` `"yt-dlp_linux_aarch64"`, `video_dir` `"videos"`, `engine` `"model.engine"`, `anchors` `"anchors.npy"` and `model_info` `"model.json"`. Use the `csv` module for the CSV file. Write the coordinates with 1 decimal and the score with 4 decimals.

- [ ] **Step 4: Run the tests and the linters**

Run: `uv run pytest -v && uv run ruff check && uv run ruff format --check`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add device
git commit -m "Group the code card frames into sightings and write the frames and the CSV"
```

### Task 4: Download, TensorRT engine, command line and documentation

**Files:**
- Create: `device/moecodes_device/download.py`
- Create: `device/moecodes_device/engine.py`
- Create: `device/moecodes_device/__main__.py`
- Create: `device/tests/test_download.py`
- Create: `device/README.md`
- Modify: `README.md` (a short deployment section that points to `device/README.md`), `CLAUDE.md` (the commands)

**Interfaces:**
- Consumes: `run` and `open_capture` (Task 3), `preprocess` and `postprocess` (Task 1), and the export files (Task 2).
- Produces:
  - `download(url: str, out_dir: Path, max_height: int, ytdlp: str) -> Path`: it runs `[ytdlp, "-f", "bv*[height<=<max_height>][vcodec^=avc1]", "-S", "res,fps", "--print", "after_move:filepath", "-o", str(out_dir / "%(id)s.%(ext)s"), url]` with `check=True` and `stdout=subprocess.PIPE`. It returns `Path` of the last line of the output.
  - `TrtEngine(engine_path: Path)`, with `__call__(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]` that returns `(cls_logits[0], bbox_regression[0])`. It uses the TensorRT 8.2 binding API (`get_binding_index`, `execute_v2`) and PyCUDA buffers that it allocates one time.
  - `python3 -m moecodes_device <url_or_path> --out-dir <dir> [--config device/config.json]`. If the argument is an existing file, the program uses the file. Otherwise it downloads the URL to `video_dir`. Then it calls `run` with `detect = lambda frame: postprocess(*engine(preprocess(frame, info)), anchors, info, config["score_threshold"], frame.shape[:2])`.

- [ ] **Step 1: Write the failing tests in `device/tests/test_download.py`**

Each test writes a fake `ytdlp` shell script to `tmp_path` with mode `0o755`.

```python
def test_download_returns_printed_path_and_selects_h264(tmp_path):
    # the fake script writes its arguments to args.txt and prints "noise\n<tmp>/abc.mp4"
    path = download("https://youtu.be/abc", tmp_path, 720, str(fake))
    assert path == tmp_path / "abc.mp4"
    assert "bv*[height<=720][vcodec^=avc1]" in (tmp_path / "args.txt").read_text()

def test_download_fails_when_ytdlp_fails(tmp_path):
    # the fake script does "exit 1"
    with pytest.raises(subprocess.CalledProcessError):
        download("https://youtu.be/abc", tmp_path, 720, str(fake))
```

- [ ] **Step 2: Run the tests and make sure they fail**

Run: `uv run pytest device/tests/test_download.py -v`
Expected: FAIL with an ImportError.

- [ ] **Step 3: Implement `download`, `TrtEngine` and `__main__`**

`TrtEngine` and `__main__` cannot run on the workstation. Keep the `tensorrt` and `pycuda` imports inside `engine.py`, so that the tests can import the other modules.

- [ ] **Step 4: Write `device/README.md`**

The README tells the user how to set up the Nano and how to run the pipeline:
- Copy `device/` and the export files to the Nano.
- Install `python3-numpy`, and build PyCUDA with `pip3 install pycuda`.
- Download `yt-dlp_linux_aarch64` from the yt-dlp releases, and run `chmod +x`.
- Set up swap, if the Nano image does not have it.
- Build the engine with `trtexec --onnx=model.onnx --saveEngine=model.engine --fp16 --workspace=<MB>`.
- Run the pipeline with the command from the Interfaces block.
- Record the memory with `tegrastats`.

- [ ] **Step 5: Run the tests and the linters**

Run: `uv run pytest -v && uv run ruff check && uv run ruff format --check && uv run --extra cpu ty check`
Expected: all pass.

- [ ] **Step 6: Run the download one time on the workstation**

Run: `cd device && uv run python -m moecodes_device https://youtu.be/XI9Tpc6BCfs --out-dir /tmp/x` with `"ytdlp": "yt-dlp"` in a copy of the config. The program stops at the import of `tensorrt`, after the download. This is expected on the workstation.
Expected: `videos/XI9Tpc6BCfs.mp4` is a 1280x720, 60 fps, `avc1` file (check with `ffprobe`). Delete the file after the check.

- [ ] **Step 7: Commit**

```bash
git add device README.md CLAUDE.md
git commit -m "Add the download, the TensorRT engine and the device command line"
```

### Task 5: Acceptance evaluation script

**Files:**
- Create: `scripts/evaluate_sightings.py`
- Create: `tests/test_evaluate_sightings.py`

**Interfaces:**
- Consumes: `moecodes.detection.split_frames`, `train.yaml` (`val_fraction`, through `OmegaConf.load`), and a `detections.csv` from Task 3.
- Produces: `evaluate(rows: list[dict[str, str]], val_times: list[float], positive_times: list[float], tolerance: float) -> dict[str, float]`, with the keys `found_share` and `false_sightings`. Also `main(csv_path: Path, dataset_dir: Path, videos_dir: Path) -> None`, which prints one line for each video, as `add_cvat_video.py` does.
- Definitions:
  - A sighting spans from its first `time_s` to its last `time_s`, with `tolerance` added on each side.
  - `tolerance` is one frame period of the 360p source video (`1 / fps`, with the fps from `data/videos/<id>.*`).
  - A labeled frame is "found" if its time is in a sighting span.
  - A false sighting is a sighting that starts at or after the first validation time and contains no labeled positive time.
  - Only the validation frames of `split_frames(dataset_dir, val_fraction)` count. The time of a dataset frame is its frame number divided by the source fps.

- [ ] **Step 1: Write the failing tests**

```python
def test_evaluate_counts_found_frames_and_false_sightings():
    rows = [{"sighting": "0", "time_s": "10.0"}, {"sighting": "0", "time_s": "11.0"},
            {"sighting": "1", "time_s": "20.0"}]
    result = evaluate(rows, val_times=[5.0], positive_times=[10.5, 30.0], tolerance=0.1)
    assert result == {"found_share": 0.5, "false_sightings": 1}
```

- [ ] **Step 2: Run the test and make sure it fails**

Run: `uv run pytest tests/test_evaluate_sightings.py -v`
Expected: FAIL. Load the script with `importlib`, as `tests/test_add_cvat_video.py` does.

- [ ] **Step 3: Implement `evaluate` and `main`**

- [ ] **Step 4: Run all checks**

Run: `uv run --extra cpu pytest -v && uv run ruff check && uv run ruff format --check && uv run --extra cpu ty check`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add scripts tests
git commit -m "Add the acceptance evaluation of the device sightings"
```

### Task 6: Acceptance on the Nano (the user runs it)

The user must run this task on the Jetson Nano. Claude gives the exact commands.

- [ ] **Step 1:** Do the setup from `device/README.md`, and build the engine with `trtexec`. Record the `trtexec` throughput.
- [ ] **Step 2:** Run the pipeline on `https://youtu.be/10HN3SMforI` and `https://youtu.be/XI9Tpc6BCfs`, with `tegrastats` in a second terminal. Record the speed from the log and the peak memory.
- [ ] **Step 3:** If the download does not work on the Nano, download the videos on the workstation with the same format and copy them. Then run the pipeline with the file path.
- [ ] **Step 4:** Copy the two `detections.csv` files to the workstation. Run `uv run python scripts/evaluate_sightings.py <csv> data/kaggle-dataset/frames data/videos` for each file.
- [ ] **Step 5:** Add the results to the PR description: found share, false sightings, speed and peak memory for each video. These are measurements, not a gate.
