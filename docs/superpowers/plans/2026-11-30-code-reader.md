# Code Reader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Read the code on each code card sighting and give a best guess with a confidence value, on
the Jetson Nano, after the detector.

**Architecture:** A corner model finds the 4 corners of the code line in a card crop. A perspective
warp makes an upright strip, and a CRNN recognizer with CTC reads it. A vote over the frames of a
sighting gives the best guess. The device crop, warp, input normalization and decoding are plain
NumPy and OpenCV functions in `device/moecodes_device/reader.py`. The training imports the same
functions, so the training and the device process the images in the same way.

**Tech Stack:** PyTorch and torchvision (training), Hydra and Pydantic (configs), ONNX opset 11,
TensorRT 8.2 and PyCUDA (device), NumPy and OpenCV (device, Python 3.6), PaddleOCR (workstation
bootstrap only, PEP 723 inline dependency), CVAT (labels), Kaggle (data).

**Spec:** `docs/superpowers/specs/2026-11-30-code-reader-design.md`

## Global Constraints

- Device code (`device/`) runs on Python 3.6: no dataclasses, no `from __future__ import
  annotations`, use `typing.List`, `Tuple`, `Callable`. Only the standard library, NumPy, OpenCV,
  TensorRT and PyCUDA.
- Device code must not import `moecodes`. Workstation code may import `moecodes_device`.
- ONNX opset 11, static input shapes, batch size 1. Engines are built on the Nano with
  `trtexec --fp16`.
- No magic numbers: tunable values go in Hydra configs (workstation) or `config.json` (device).
  Fixed values get a comment.
- Each Hydra config has a Pydantic model in `src/moecodes/config.py` with `extra="forbid"` and
  `frozen=True`.
- A code has 13 characters in the groups 3-4-3-3, for example `J7N-HGWV-DG9-TXJ`. The format regex
  is `^[A-Z0-9]{3}-[A-Z0-9]{4}-[A-Z0-9]{3}-[A-Z0-9]{3}$` for the alphabet A–Z and 0–9. The
  alphabet is a config value.
- A read without exactly 13 characters gets a confidence of 0 and does not go into the vote.
- No horizontal flips in any augmentation. They make mirror text.
- The detector stage and the code reader stage run in separate child processes.
- Validation split by sighting: the last `val_fraction` of the sightings of each video. Drop a
  validation sighting whose code also occurs in a training sighting.
- Checked `codes.csv` `kind` values: `code`, `unreadable`, `no_card`. Only `code` rows have a code.
- Write all prose (docstrings, comments, docs, commit messages) in ASD-STE100 Simplified Technical
  English. Google docstrings.
- Run `uv run ruff check`, `uv run ruff format`, `uv run --extra cpu ty check` and
  `uv run --extra cpu pytest` before each commit.

## Review Focus

1. A card box at the frame edge: the crop goes outside the frame. Expect black padding, no error
   (test in Task 5).
2. The corner model gives a degenerate quadrilateral (all corners at one point). Expect a strip of
   the correct size and no exception (test in Task 5).
3. The read stage runs a second time on the same output folder. Expect the `code` and
   `code_confidence` columns one time only, with the new values (test in Task 12).
4. A video without a code card: `detections.csv` has only the header. Expect a `codes.csv` with
   only the header (test in Task 12).
5. PaddleOCR text with lowercase letters, spaces or missing dashes, for example `j7n hgwv dg9txj`.
   Expect the normalized code `J7N-HGWV-DG9-TXJ` (test in Task 3).

## File Structure

| File | Responsibility |
|---|---|
| `device/pyproject.toml` | Makes `moecodes_device` an installable package for the workstation. |
| `device/moecodes_device/reader.py` | Crop, warp, input normalization, CTC decoding, code format, vote. |
| `device/moecodes_device/read.py` | Read stage: reads each box, updates `detections.csv`, writes `codes.csv`. CLI. |
| `device/moecodes_device/detect.py` | Detector stage CLI (moved from `__main__.py`). |
| `device/moecodes_device/__main__.py` | Download, then the two stages as child processes. |
| `device/moecodes_device/engine.py` | TensorRT engine with configurable binding names. |
| `scripts/detect_onnx.py` | Detector stage on the workstation with onnxruntime. |
| `scripts/read_onnx.py` | Read stage on the workstation with onnxruntime. |
| `scripts/propose_codes.py` | PaddleOCR code proposals and contact sheets. |
| `scripts/add_code_video.py` | Put one checked video in the code reader dataset folder. |
| `scripts/evaluate_codes.py` | End-to-end evaluation of a read output against the checked codes. |
| `src/moecodes/cvat.py` | Read and write CVAT for images 1.1 XML polygons. |
| `src/moecodes/code_dataset.py` | Load the dataset, split by sighting, corner and strip datasets. |
| `src/moecodes/synthetic.py` | Random codes and synthetic strips. |
| `src/moecodes/reader_models.py` | Corner model and CRNN recognizer. |
| `src/moecodes/train_corners.py`, `train_reader.py` | Training entry points. |
| `src/moecodes/export_reader.py` | ONNX export of the two models and their info files. |
| `src/moecodes/prelabel_corners.py` | Polygon pre-labels for CVAT. |

### Code reader dataset layout

`data/code-dataset/frames/<video_id>/` with `images/<video_id>_<frame:06d>.jpg` (720p sighting
frames), `detections.csv` (the device output, unchanged), `codes.csv` (checked) and
`polygons.csv`. `polygons.csv` has the columns `frame, x1, y1, x2, y2, x3, y3, x4, y4, readable`,
in frame pixels, corners in reading order, `readable` is `0` or `1`. Checked `codes.csv` has the
columns `video_id, sighting, kind, code, proposal, proposal_score`.

---

### Task 1: Make `moecodes_device` a package of the workstation environment

**Files:**
- Create: `device/pyproject.toml`
- Modify: `pyproject.toml` (dependencies and `[tool.uv.sources]`)

**Interfaces:**
- Produces: `import moecodes_device` works in `uv run python` and in `src/moecodes`.

- [ ] **Step 1:** Write `device/pyproject.toml`: name `moecodes-device`, `requires-python = ">=3.6"`,
  `dependencies = ["numpy", "opencv-python-headless"]`, build backend `uv_build` (same version range
  as the root), and `[tool.uv.build-backend] module-root = ""`. The Nano does not install this
  package. It runs the folder with `python3 -m`.
- [ ] **Step 2:** Add `"moecodes-device"` to the root `dependencies` and
  `moecodes-device = { path = "device", editable = true }` to `[tool.uv.sources]`. Run `uv lock`.
- [ ] **Step 3:** Run `uv run --extra cpu python -c "import moecodes_device.detector"` and the full
  check list. Expected: no error, all tests pass.
- [ ] **Step 4:** Commit: "Install the device package in the workstation environment".

### Task 2: Detector stage on the workstation with onnxruntime

**Files:**
- Create: `scripts/detect_onnx.py`

**Interfaces:**
- Consumes: `moecodes_device.pipeline.run`, `moecodes_device.detector.preprocess`, `postprocess`.
- Produces: `uv run --extra cpu python scripts/detect_onnx.py <video> <out_dir> <export_dir>`
  writes `<out_dir>/<video_id>/frames/*.jpg` and `detections.csv`, the same as the Nano.

- [ ] **Step 1:** Write `main(video: Path, out_dir: Path, export_dir: Path) -> None`. It loads
  `model.onnx`, `anchors.npy` and `model.json` from `export_dir`, and `score_threshold`,
  `jpeg_quality` and `max_gap_seconds` from `device/config.json`. It calls `run` with
  `capture_pipeline=""`. No test: the parts have tests, and this is glue.
- [ ] **Step 2:** Run it on `data/videos/XI9Tpc6BCfs.mp4` after a 720p60 H.264 download with the
  format from `device/README.md`. Expected: 46 of 46 and 10 false sightings with
  `scripts/evaluate_sightings.py`, as in PR #11.
- [ ] **Step 3:** Commit: "Run the device detector stage on the workstation".

### Task 3: Code proposals with PaddleOCR

**Files:**
- Create: `scripts/propose_codes.py`
- Test: `tests/test_propose_codes.py` (load the script as `tests/test_add_cvat_video.py` does)

**Interfaces:**
- Produces: `uv run --script scripts/propose_codes.py <video_out_dir>` writes
  `<video_out_dir>/codes.csv` with the columns `video_id, sighting, kind, code, proposal,
  proposal_score`, and `<video_out_dir>/sheets/<sighting>.jpg`.
- Produces: `normalize_code(text: str) -> str | None` and
  `pick_code(reads: list[tuple[str, float]]) -> tuple[str, float]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_normalize_code_fixes_case_spaces_and_dashes():
    assert propose_codes.normalize_code("j7n hgwv dg9txj") == "J7N-HGWV-DG9-TXJ"
    assert propose_codes.normalize_code("Pokemon.com/Redeem") is None

def test_pick_code_takes_the_highest_score_sum():
    reads = [("J7N-HGWV-DG9-TXJ", 0.6), ("J7N-HGWV-DG9-TXJ", 0.5), ("J7N-HGWV-DG8-TXJ", 0.9)]
    assert propose_codes.pick_code(reads) == ("J7N-HGWV-DG9-TXJ", 1.1)
    assert propose_codes.pick_code([]) == ("", 0.0)
```

- [ ] **Step 2:** Run `uv run --extra cpu pytest tests/test_propose_codes.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. The PEP 723 header declares `paddleocr`, `paddlepaddle` and
  `opencv-python-headless`. Import PaddleOCR inside `main`, so the tests run without it.
  `normalize_code` removes everything except letters and digits, makes them uppercase, and accepts
  exactly 13 characters. `main` crops each box of `detections.csv` from its frame, runs PaddleOCR
  with its orientation correction, and keeps the normalized reads. Each sighting gets
  `kind=code` with the picked code if there is a read, else `kind=unreadable` and an empty code.
  `proposal` and `proposal_score` keep the pick for the record. The contact sheet shows up to 8
  card crops of the sighting with the proposal text. The maximum number of crops is a constant with
  a comment.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5 (risk 2):** Run `uv run --script scripts/propose_codes.py data/codes/XI9Tpc6BCfs`
  on the Task 2 output. Expected: PaddleOCR installs and `codes.csv` has proposals.
- [ ] **Step 6:** Commit: "Propose the codes of the sightings with PaddleOCR".

### Task 4: User checkpoint A — checked codes and CVAT point order

The user does these steps. Do not continue to Task 6 before step 3 is done.

- [ ] **Step 1:** Run Task 2 and Task 3 on both dataset videos into `data/codes/<video_id>`.
- [ ] **Step 2:** The user checks each sighting with its contact sheet and corrects `kind` and
  `code` in `codes.csv`.
- [ ] **Step 3 (risk 1):** In CVAT, make a project with the label `code_line` (polygon) and a
  mutable checkbox attribute `readable`, default false. Make a task with a few frames of
  `data/codes/XI9Tpc6BCfs/frames`. Draw one polygon from the top-left corner of the text in reading
  order. Export in the "CVAT for images 1.1" format. Expected: the `points` of the polygon in
  `annotations.xml` are in the drawn order. If not, stop and tell the user.

### Task 5: Device geometry, decoding and vote

**Files:**
- Create: `device/moecodes_device/reader.py`
- Test: `device/tests/test_reader.py` (Python 3.6 compatible)

**Interfaces:**
- Produces (all in `moecodes_device.reader`):
  - `CODE_GROUPS = (3, 4, 3, 3)` and `CODE_LENGTH = 13`, with a comment.
  - `crop_matrix(box: np.ndarray, margin: float, size: int) -> np.ndarray`: a `2x3` affine matrix
    that maps frame pixels to the pixels of a square `size x size` crop. The crop center is the box
    center. The crop side is the longer box side times `1 + 2 * margin`.
  - `apply_crop(frame: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray`: `cv2.warpAffine`
    with `INTER_LINEAR` and a black constant border.
  - `crop_to_frame(points: np.ndarray, matrix: np.ndarray) -> np.ndarray`: maps `(4, 2)` crop
    points to frame points.
  - `warp_strip(frame: np.ndarray, corners: np.ndarray, strip_size: Tuple[int, int]) -> np.ndarray`:
    a grayscale `uint8` strip of `(height, width)`. Corner 0 goes to the strip top-left, then
    clockwise.
  - `strip_input(strip: np.ndarray) -> np.ndarray`: `float32` `(1, 1, height, width)`, values
    `(pixel / 255 - 0.5) / 0.5`. The constants get a comment.
  - `ctc_decode(probs: np.ndarray, alphabet: str) -> Tuple[str, np.ndarray]`: greedy decoding of
    `(time, classes)` probabilities. Class 0 is the CTC blank, class `i + 1` is `alphabet[i]`.
    Returns the text and the maximum probability of each output character. The probability of a
    character is the largest probability of the time steps that merge into it.
  - `format_code(text: str) -> str`: adds the dashes of `CODE_GROUPS`.
  - `vote(reads: List[Tuple[str, np.ndarray]]) -> Tuple[str, float, int]`: returns the formatted
    code, the confidence and the number of valid reads. Only reads with `CODE_LENGTH` characters
    count. Algorithm of the spec: sum the character probabilities at each position, take the
    character with the largest sum, the confidence is the mean over the positions of the winning sum
    divided by the total sum at that position. No valid read gives `("", 0.0, 0)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_crop_maps_box_center_to_crop_center_and_back():
    m = crop_matrix(np.array([100.0, 50.0, 300.0, 150.0]), 0.1, 160)
    center = cv2.transform(np.array([[[200.0, 100.0]]]), m)[0, 0]
    np.testing.assert_allclose(center, [80, 80], atol=1e-6)
    points = np.array([[1.0, 2.0], [150.0, 3.0], [140.0, 90.0], [5.0, 80.0]])
    back = cv2.transform(crop_to_frame(points, m)[np.newaxis], m)[0]
    np.testing.assert_allclose(back, points, atol=1e-4)

def test_crop_pads_a_box_at_the_frame_edge():
    frame = np.full((100, 100, 3), 255, np.uint8)
    crop = apply_crop(frame, crop_matrix(np.array([80.0, 80.0, 100.0, 100.0]), 0.1, 32), 32)
    assert crop.shape == (32, 32, 3) and crop[-1, -1].sum() == 0 and crop[0, 0].sum() > 0

def test_warp_turns_an_upside_down_line_upright():
    # The line spans x 20-180 and y 20-80, and its text is upside down. So the text
    # start (its top-left corner) is at the bottom-right of the line.
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[70:80, 160:180] = 255  # Marker at the text start.
    corners = np.array([[180.0, 80.0], [20.0, 80.0], [20.0, 20.0], [180.0, 20.0]])
    strip = warp_strip(frame, corners, (32, 128))
    assert strip[:3, :3].min() > 200 and strip[-3:, -3:].max() < 50

def test_warp_of_a_degenerate_quadrilateral_gives_a_strip():
    strip = warp_strip(np.zeros((50, 50, 3), np.uint8), np.full((4, 2), 10.0), (32, 128))
    assert strip.shape == (32, 128)

def test_ctc_decode_merges_repeats_and_removes_blanks():
    alphabet = "AB"
    # Time steps: A A blank A B (classes: blank, A, B).
    probs = np.array([[.1, .8, .1], [.2, .7, .1], [.9, .05, .05], [.1, .6, .3], [.1, .2, .7]])
    text, char_probs = ctc_decode(probs, alphabet)
    assert text == "AAB"
    np.testing.assert_allclose(char_probs, [0.8, 0.6, 0.7])

def test_vote_weights_each_position_and_skips_invalid_reads():
    code, wrong = "J7NHGWVDG9TXJ", "J7NHGWVDG8TXJ"
    reads = [(code, np.full(13, 0.9)), (wrong, np.full(13, 0.5)), ("J7N", np.ones(3))]
    best, confidence, n = vote(reads)
    assert best == "J7N-HGWV-DG9-TXJ" and n == 2
    assert confidence == pytest.approx((12 + 0.9 / 1.4) / 13)
    assert vote([]) == ("", 0.0, 0)
```

- [ ] **Step 2:** Run `uv run --extra cpu pytest device/tests/test_reader.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the functions in `device/moecodes_device/reader.py`.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: "Add the crop, warp, CTC decoding and vote of the code reader".

### Task 6: CVAT polygons and the code reader dataset folder

**Files:**
- Create: `src/moecodes/cvat.py`, `scripts/add_code_video.py`
- Test: `tests/test_cvat.py`, `tests/test_add_code_video.py`

**Interfaces:**
- Produces: `Polygon = tuple[np.ndarray, bool]` (corners `(4, 2)` in frame pixels, readable).
- Produces: `read_polygons(xml: str) -> dict[str, list[Polygon]]` (key: image name) and
  `write_polygons(polygons: dict[str, list[Polygon]], size: tuple[int, int]) -> str` in
  `moecodes.cvat`. Both read and write the "CVAT for images 1.1" XML, label `code_line`, attribute
  `readable`. `read_polygons` keeps the point order and raises `ValueError` for a polygon that does
  not have 4 points, with the image name in the message.
- Produces: `uv run python scripts/add_code_video.py <export.zip> data/codes/<video_id>
  data/code-dataset/frames` writes the dataset layout above. It raises `ValueError` if a `kind` is
  not one of the three values, or if a `code` row has no valid code, or a non-`code` row has a code.

- [ ] **Step 1: Write the failing tests**

```python
def test_polygons_keep_their_point_order_through_xml():
    polygons = {"v_000010.jpg": [(np.array([[9.0, 1], [1, 1], [1, 5], [9, 5]]), True)]}
    back = cvat.read_polygons(cvat.write_polygons(polygons, (720, 1280)))
    np.testing.assert_allclose(back["v_000010.jpg"][0][0], polygons["v_000010.jpg"][0][0])
    assert back["v_000010.jpg"][0][1] is True

def test_a_polygon_without_4_points_raises():
    # XML with one polygon of 5 points on image "v_000010.jpg".
    with pytest.raises(ValueError, match="v_000010.jpg"):
        cvat.read_polygons(FIVE_POINT_XML)
```

  `tests/test_add_code_video.py` has one test that writes the layout (images copied, one
  `polygons.csv` row with the corners and `readable`, `codes.csv` and `detections.csv` copied) and
  one test that a `codes.csv` row with `kind=no_card` and a code raises `ValueError`.

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement with `xml.etree.ElementTree`. The script reads `annotations.xml` from
  the export zip.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Add the code reader steps to `README.md` (Task 2, Task 3, checkpoint, CVAT, this
  script, Kaggle upload with `-r zip` from `data/code-dataset`) and the commands to `CLAUDE.md`.
- [ ] **Step 6:** Commit: "Add the CVAT polygons to the code reader dataset".

### Task 7: User checkpoint B — first labeled video and the Kaggle dataset

- [ ] **Step 1:** The user labels the polygons of the first video in CVAT with the rules of the
  spec (Workstation step 4), with tracks and key frames.
- [ ] **Step 2:** Run `scripts/add_code_video.py` for the video.
- [ ] **Step 3:** The user makes the new private Kaggle dataset from `data/code-dataset` and gives
  its handle. Put the handle with its version in `kaggle_dataset` of Tasks 9 and 10.

### Task 8: Dataset loading, split by sighting and samples

**Files:**
- Create: `src/moecodes/code_dataset.py`
- Test: `tests/test_code_dataset.py`

**Interfaces:**
- Consumes: `moecodes_device.reader` (Task 5).
- Produces:
  - `Sample` (a `NamedTuple`): `image_path: Path, box: np.ndarray, corners: np.ndarray,
    readable: bool, code: str, video_id: str, sighting: int`. `code` has no dashes; it is empty for
    a non-`code` sighting.
  - `load_samples(dataset_dir: Path) -> list[Sample]`: one sample for each polygon. The box of a
    polygon is the box of its frame in `detections.csv` that contains the polygon centroid. A
    polygon without such a box is skipped with a warning log.
  - `split_sightings(samples: list[Sample], val_fraction: float) -> tuple[list[Sample],
    list[Sample]]`: per video, the last `val_fraction` of the sighting numbers are validation. Then
    drop validation samples whose code is in a training sample.

- [ ] **Step 1: Write the failing tests**

```python
def test_split_uses_the_last_sightings_and_drops_seen_codes():
    samples = [make_sample("v", s, code) for s, code in
               [(0, "A" * 13), (1, "B" * 13), (2, "C" * 13), (3, "A" * 13)]]
    train, val = split_sightings(samples, 0.5)
    assert [s.sighting for s in train] == [0, 1]
    assert [s.sighting for s in val] == [2]  # Sighting 3 has a training code.

def test_load_samples_matches_each_polygon_to_the_box_around_it(tmp_path):
    # One frame with two boxes; the polygon is inside the second box.
    ...
    assert np.array_equal(load_samples(tmp_path)[0].box, second_box)
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit: "Load the code reader samples and split them by sighting".

### Task 9: Corner model and its training

**Files:**
- Create: `src/moecodes/reader_models.py` (corner part), `src/moecodes/train_corners.py`,
  `src/moecodes/configs/train_corners.yaml`
- Modify: `src/moecodes/config.py` (`CornerTrainConfig`), `src/moecodes/code_dataset.py`
  (`CornerDataset`)
- Test: `tests/test_code_dataset.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `build_corner_model() -> nn.Module`: input `(B, 3, size, size)`, normalized as
  `moecodes_device.detector.preprocess` does with ImageNet mean and std; output `(B, 8)` in
  `[0, 1]` (sigmoid), the corners in reading order as fractions of the crop size. Backbone:
  torchvision `mobilenet_v3_small` with ImageNet weights and a linear head (builder may change the
  backbone).
- Produces: `CornerDataset(samples, input_size, margin, augment: bool)` returns
  `(image: Tensor, corners: Tensor)`. It builds the matrix with `crop_matrix`, composes a random
  rotation (any angle), scale and shift around the crop center when `augment` is true, and calls
  `apply_crop`. It moves the corners with the same matrix. It adds blur, brightness and JPEG noise.
  No flips.
- Produces: `CornerTrainConfig` fields: `kaggle_dataset, val_fraction, input_size, margin,
  max_rotation_degrees, max_scale, max_shift, epochs, batch_size, learning_rate, weight_decay,
  num_workers, device`.
- Produces: the training writes `model.pt` and `info.json` (`input_size`, `margin`, `image_mean`,
  `image_std`) to the Hydra output folder. It logs the mean corner error in crop pixels on the
  validation samples for each epoch. Loss: smooth L1. Optimizer: AdamW with cosine schedule.

- [ ] **Step 1: Write the failing test**

```python
def test_corner_augmentation_moves_the_corners_with_the_image(tmp_path):
    # A black frame with a white 5x5 square at each labeled corner; a box around them.
    image, corners = CornerDataset([sample], 64, 0.1, augment=True)[0]
    black = image[:, 0, 0].mean()  # The crop corner is padding or black frame.
    for x, y in (corners.numpy().reshape(4, 2) * 64).round().astype(int):
        assert image[:, y - 1 : y + 2, x - 1 : x + 2].mean() > black
```

- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement the model, the dataset, the config, the YAML and the entry point
  (pattern of `moecodes.train`). Add `train_corners.yaml` to the config validation test.
- [ ] **Step 4:** Run all tests. Expected: PASS.
- [ ] **Step 5:** Smoke run: `uv run --extra cpu python -m moecodes.train_corners epochs=1
  device=cpu` on the first video. Expected: the run ends and writes `model.pt` and `info.json`.
- [ ] **Step 6:** Commit: "Train the corner model of the code line".

### Task 10: Synthetic strips, recognizer and its training

**Files:**
- Create: `src/moecodes/synthetic.py`, `src/moecodes/train_reader.py`,
  `src/moecodes/configs/train_reader.yaml`, a freely licensed font and its license under
  `assets/fonts/`
- Modify: `src/moecodes/reader_models.py` (recognizer), `src/moecodes/code_dataset.py`
  (`StripDataset`), `src/moecodes/config.py` (`ReaderTrainConfig`)
- Test: `tests/test_synthetic.py`, `tests/test_reader_models.py`

**Interfaces:**
- Produces: `random_code(rng: np.random.Generator, alphabet: str) -> str` (13 characters, no
  dashes) and `render_strip(code: str, font_path: Path, strip_size: tuple[int, int], rng) ->
  np.ndarray` (grayscale `uint8` with dark text and the dashes, then blur, perspective, contrast,
  noise and JPEG compression).
- Produces: `build_recognizer(num_classes: int, strip_size: tuple[int, int]) -> nn.Module`: input
  `strip_input` tensors `(B, 1, h, w)`, output logits `(B, T, num_classes)`. CRNN with a CTC head;
  the builder picks the layers. LSTM is supported by TensorRT 8.2 at opset 11.
- Produces: `StripDataset(samples, strip_size, alphabet, corner_jitter, synthetic_fraction,
  font_path, augment)` returns `(strip: Tensor, target: Tensor)`. Real strips come from
  `warp_strip` on the frame with jittered corners, only for `readable` samples. Each item is
  synthetic with the probability `synthetic_fraction`. The target holds the class indices
  (`alphabet.index(c) + 1`). Validation uses `augment=False` and `synthetic_fraction=0`.
- Produces: `ReaderTrainConfig` fields: `kaggle_dataset, val_fraction, strip_size, alphabet,
  font_path, corner_jitter, synthetic_fraction, epochs, batch_size, learning_rate, weight_decay,
  num_workers, device`. `alphabet` default `ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789`.
- Produces: the training writes `model.pt` and `info.json` (`strip_size`, `alphabet`). It logs the
  share of exact reads (`ctc_decode` of `moecodes_device.reader`) on the validation strips for each
  epoch. Loss: `nn.CTCLoss(blank=0)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_render_strip_draws_dark_text_on_a_light_strip():
    strip = render_strip("J7NHGWVDG9TXJ", FONT, (32, 192), np.random.default_rng(0))
    assert strip.shape == (32, 192) and strip.dtype == np.uint8
    assert strip.min() < 100 < strip.mean()

def test_recognizer_gives_enough_time_steps_for_a_code():
    logits = build_recognizer(37, (32, 192))(torch.zeros(2, 1, 32, 192))
    assert logits.shape[0] == 2 and logits.shape[2] == 37
    assert logits.shape[1] >= 2 * 13  # CTC needs room for repeats and blanks.
```

- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement the font, the synthetic strips, the recognizer, the dataset, the config,
  the YAML and the entry point. Add `train_reader.yaml` to the config validation test.
- [ ] **Step 4:** Run all tests. Expected: PASS.
- [ ] **Step 5:** Smoke run: `uv run --extra cpu python -m moecodes.train_reader epochs=1
  device=cpu`. Expected: the run ends and writes `model.pt` and `info.json`.
- [ ] **Step 6:** Compare the alphabet with the characters of the checked codes. Report the
  characters that do not occur to the user. Do not change the alphabet without the user.
- [ ] **Step 7:** Commit: "Train the code recognizer with real and synthetic strips".

### Task 11: ONNX export and the read on the workstation

**Files:**
- Create: `src/moecodes/export_reader.py`, `src/moecodes/configs/export_reader.yaml`,
  `scripts/read_onnx.py`
- Modify: `src/moecodes/config.py` (`ReaderExportConfig`: `corner_dir, reader_dir, opset`; the
  dirs are the training output folders)
- Test: `tests/test_export_reader.py`

**Interfaces:**
- Produces: the export writes `corners.onnx` (input `image`, output `corners`), `corners.json`
  (copy of the corner `info.json`), `reader.onnx` (input `strip`, output `probs`, the softmax of the
  logits, shape `(1, T, C)`) and `reader.json` (copy of the reader `info.json`).
- Produces: `make_read_box(corner_engine, corner_info, reader_engine, reader_info) ->
  Callable[[np.ndarray, np.ndarray], Tuple[str, np.ndarray]]` in `moecodes_device.read`. An engine
  is a callable that takes one input array and returns a list of output arrays without the batch
  dimension. `read_box(frame, box)` does: `crop_matrix`, `apply_crop`, `preprocess` (detector,
  with the crop size as `input_size`), corner engine, `crop_to_frame`, `warp_strip`,
  `strip_input`, reader engine, `ctc_decode`. Put the function in `read.py` now; Task 12 adds the
  rest of the module.
- Produces: `uv run --extra cpu python scripts/read_onnx.py <video_out_dir> <export_dir>` runs the
  read stage (Task 12 `read_video`) with onnxruntime sessions.

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_device_read_matches_the_torch_models(tmp_path):
    # Untrained models with fixed seeds, exported with opset 11.
    # For a random frame and box: compare onnxruntime corners with the torch corners (atol 1e-4)
    # and the device read_box text and character probabilities with torch + ctc_decode (atol 1e-4).
```

- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement the export, `make_read_box` and the script stub that Task 12 completes.
- [ ] **Step 4:** Run the test. Expected: PASS.
- [ ] **Step 5:** Commit: "Export the corner model and the recognizer to ONNX".

### Task 12: Read stage and the end-to-end device command

**Files:**
- Modify: `device/moecodes_device/read.py`, `device/moecodes_device/engine.py`,
  `device/moecodes_device/__main__.py`, `device/config.json`, `device/README.md`
- Create: `device/moecodes_device/detect.py`
- Test: `device/tests/test_read.py`

**Interfaces:**
- Produces: `read_video(video_dir: Path, read_box: Callable[[np.ndarray, np.ndarray],
  Tuple[str, np.ndarray]]) -> Path` in `moecodes_device.read`. It reads each box of
  `detections.csv` from its frame in `frames/`, sets `code` (the read text, formatted with
  `format_code` if it has 13 characters, else unchanged) and `code_confidence` (product of the
  character probabilities, 0 for a read without 13 characters). It rewrites `detections.csv` with
  the two columns at the end (replaced if they exist), and writes `codes.csv` with the columns
  `video_id, sighting, code, confidence, reads` from `vote`. It returns the `codes.csv` path.
- Produces: `TrtEngine(engine_path: Path, input_name: str, output_names: List[str])`;
  `__call__(image) -> List[np.ndarray]` without the batch dimension. The detector uses
  `"image"` and `["cls_logits", "bbox_regression"]`.
- Produces: `python3 -m moecodes_device.detect <video_path> --out-dir <dir> [--config]` (the old
  detection code of `__main__.py`), `python3 -m moecodes_device.read <video_dir> [--config]`, and
  `python3 -m moecodes_device <url_or_path> --out-dir <dir> [--config]`, which downloads and then
  runs the two modules one after the other with `subprocess.run([sys.executable, "-m", ...],
  check=True)`.
- Produces: new `config.json` keys `corner_engine`, `corner_info`, `reader_engine`, `reader_info`.

- [ ] **Step 1: Write the failing tests** (fake `read_box`, frames written with `cv2.imwrite`)

```python
def test_read_video_adds_the_reads_and_votes_each_sighting(video_dir):
    # Sighting 0: two boxes read as the code; sighting 1: one box read as "J7N".
    rows, codes = read_outputs(read_video(video_dir, fake_read_box))
    assert [r["code"] for r in rows] == ["J7N-HGWV-DG9-TXJ", "J7N-HGWV-DG9-TXJ", "J7N"]
    assert rows[2]["code_confidence"] == "0.0000"
    assert [(c["sighting"], c["code"], c["reads"]) for c in codes] == [
        ("0", "J7N-HGWV-DG9-TXJ", "2"), ("1", "", "0")]

def test_a_second_read_replaces_the_code_columns(video_dir):
    read_video(video_dir, fake_read_box)
    read_video(video_dir, fake_read_box)
    assert header(video_dir / "detections.csv").count("code") == 1

def test_a_video_without_boxes_gives_an_empty_codes_file(empty_video_dir):
    assert read_outputs(read_video(empty_video_dir, fake_read_box))[1] == []
```

- [ ] **Step 2:** Run `uv run --extra cpu pytest device/tests/test_read.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `read_video`, the `read.py` CLI, `detect.py`, the new `__main__.py`, the
  `TrtEngine` change and the config keys. Complete `scripts/read_onnx.py`.
- [ ] **Step 4:** Run all tests, including the device tests. Expected: PASS.
- [ ] **Step 5:** Update `device/README.md`: copy the new export files, build `corners.engine` and
  `reader.engine` with `trtexec`, the new config keys, and the `read` command.
- [ ] **Step 6:** Commit: "Read the codes on the device after the detector stage".

### Task 13: Polygon pre-labels for CVAT

**Files:**
- Create: `src/moecodes/prelabel_corners.py`, `src/moecodes/configs/prelabel_corners.yaml`
- Modify: `src/moecodes/config.py` (`CornerPrelabelConfig`: `video_dir, corner_dir, device,
  out_path`)
- Test: none. `write_polygons` has a test, and the rest is glue.

**Interfaces:**
- Consumes: `moecodes.cvat.write_polygons`, `crop_matrix`, `apply_crop`, `crop_to_frame`, the
  corner training output (`model.pt`, `info.json`).
- Produces: `uv run python -m moecodes.prelabel_corners video_dir=data/codes/<id>
  corner_dir=<run>` writes a zip with `annotations.xml` for the CVAT import ("CVAT 1.1"), one
  polygon for each box of `detections.csv`, `readable` false.

- [ ] **Step 1:** Implement.
- [ ] **Step 2:** Run it on the first video and import the zip into a CVAT task. Expected: the
  polygons are on the code lines and start at the text start.
- [ ] **Step 3:** Add the step to `README.md` and `CLAUDE.md`. Commit: "Pre-label the code line
  polygons for CVAT".

### Task 14: End-to-end evaluation

**Files:**
- Create: `scripts/evaluate_codes.py`
- Test: `tests/test_evaluate_codes.py`

**Interfaces:**
- Consumes: `split_sightings` logic. Use the sighting numbers of the checked `codes.csv` with the
  same rule (last `val_fraction`, drop seen codes).
- Produces: `evaluate(output_rows: list[dict[str, str]], output_codes: list[dict[str, str]],
  checked_rows: list[dict[str, str]], checked_codes: list[dict[str, str]], val_sightings: set[int])
  -> dict[str, float]`. The rows are the `detections.csv` rows, the codes are the `codes.csv` rows. It matches each checked validation sighting to the output sighting with the
  most shared frame numbers. It returns `exact_share` and `char_share` for `code` sightings, and
  `unreadable` and `no_card` counts with the mean confidence of their matched output sightings,
  and the mean confidence of the correct and of the wrong `code` sightings.
- Produces: `uv run python scripts/evaluate_codes.py <output_video_dir>
  data/code-dataset/frames/<video_id> <val_fraction>`.

- [ ] **Step 1: Write the failing test**

```python
def test_evaluate_matches_sightings_by_shared_frames():
    # Checked sighting 4 (frames 100-110, code J7N-HGWV-DG9-TXJ) matches output
    # sighting 2 (frames 102-112, code J7N-HGWV-DG8-TXJ). Output sighting 3 (frames
    # 300-305) shares no frame. Build the rows with these values.
    result = evaluate_codes.evaluate(output_rows, output_codes, checked_rows, checked_codes, {4})
    assert result["exact_share"] == 0.0
    assert result["char_share"] == pytest.approx(12 / 13)
```

- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the test. Expected: PASS.
- [ ] **Step 5:** Commit: "Evaluate the codes against the checked codes".

### Task 15: Acceptance on the Nano (the user runs it)

- [ ] **Step 1:** Train both models on the full dataset, export them, and run
  `scripts/read_onnx.py` and `scripts/evaluate_codes.py` on both videos on the workstation.
- [ ] **Step 2:** Copy the device folder and the export files to the Nano. Build the two engines.
- [ ] **Step 3:** Run `python3 -m moecodes_device <url> --out-dir output` for both videos, with
  `tegrastats` in a second terminal.
- [ ] **Step 4:** Run `scripts/evaluate_codes.py` on the Nano outputs.
- [ ] **Step 5:** Add to the PR description for each video: exact share, character share, the
  confidence values, the speed of the read stage and the peak memory of each stage. These are
  measurements, not a gate.
