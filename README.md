# moefoe-moecodes

Find and read the code cards in Pokemon TCG card opening videos on YouTube.

A code card has a code with 13 letters and digits, for example `J7N-HGWV-DG9-TXJ`. The program runs on
a Jetson Nano 2GB developer kit. It takes a YouTube URL and gives one code for each sighting. A
sighting is one code card that stays in view in the video.

The program has two stages:

1. **Detector:** a trained SSDLite MobileNetV3 model finds the code cards in the video frames.
2. **Code reader:** zbar reads the QR code of each card box. The QR code holds the code. For a box
   without a readable QR code, the PP-OCRv5 mobile text detector and recognizer of PaddleOCR read the
   text in the box. These models need no more training. A vote over all reads of a sighting gives the
   code. The vote discards a read with a character that codes do not use, for example a vowel.
   When a hand hides part of the code, the reader gives a partial code with `?` in each hidden
   position, for example `J7N-HGWV-DG9-TX?`.

## Set up

1. Install the environment. Use the `cu132` extra on a computer with an NVIDIA GPU, or else the `cpu`
   extra:
   `uv sync --extra cu132`
2. Install the zbar library for the QR codes: `sudo apt install libzbar0`
3. Get a Kaggle API token. You need it to upload a new version of the detector dataset.
4. Get access to a CVAT server for the box labels. See [Check the labels](#check-the-labels).

## Data

The repository does not keep data. The `data/` and `outputs/` folders are local, and git ignores
them.

### Detector dataset

The labeled frames are in the public Kaggle dataset
[`michaelriedl/pokemon-code-cards-video-frames`](https://www.kaggle.com/datasets/michaelriedl/pokemon-code-cards-video-frames).
The YouTube URLs of the videos are in `videos` in `src/moecodes/configs/data.yaml`.

- Each video has every 5th frame (`frame_stride`) at a height of 360 pixels (`max_height`).
- Each frame has a checked label file in the YOLO format. Class 0 is the code card. A frame without a
  code card has an empty label file.
- The layout is `frames/<video_id>/images/<video_id>_<frame>.jpg` and
  `frames/<video_id>/labels/<video_id>_<frame>.txt`.
- Each new video goes into a new dataset version. `kaggle_dataset` in
  `src/moecodes/configs/train.yaml` sets the version for the training.

### Code reader test data

The checked codes are in `data/codes/<video_id>/`. Only the local computer has them. They are the test
data of the code reader, not training data. Each folder has:

- `frames/` and `detections.csv`: the output of the detector on the 720p video. Each row of
  `detections.csv` is one card box, with its sighting and its frame.
- `proposed_codes.csv`: one row for each sighting, with the columns `video_id`, `sighting`, `kind`,
  `code`, `proposal`, `proposal_score` and `checked`.
  - `kind` is `code`, `partial` (a code with hidden characters, for example `J7N-HGWV-DG9-TX?`),
    `unreadable` (a card with a code that a person cannot read) or `no_card` (a box without a code
    card). Only a `code` or `partial` row has a code.
  - `proposal` and `proposal_score` are the code and the confidence of the reader.
  - The review app adds `checked=true` when a person checks the row.

### Channel video list

The video list is the work queue for the full code run. Make or update it:

`uv run python -m moecodes.channel`

The command lists all videos of the channel and writes `data/channel/videos.csv`. Each row has
`relevant` and a `reason`. A relevant video is an English Pokemon opening that can have code cards.

- An `exclude` term or a year from 1996 to 2009 in parentheses gives `excluded:<term>`. Examples
  are Japanese sets, vintage sets and toys.
- Else an `include` term gives `included:<term>`. Examples are Pokemon words and English set names.
- Else the reason is `no_match`.

The terms are in `src/moecodes/configs/channel.yaml`. Add a new set there. The filter keeps an
unclear Pokemon title, because the detector finds no cards in a video without code cards. To
correct a row, change `relevant` and set `checked=true`. The next run keeps the checked rows and
adds the new videos.

## Check the labels

The project uses two tools to check the labels, one for each kind of label:

| Labels | Tool | Why |
|---|---|---|
| Boxes of the detector | CVAT | It shows each frame with its boxes, and it has tools to draw and correct boxes. |
| Codes of the sightings | `scripts/review_codes.py` | It shows all crops of a sighting next to the proposed code, so you check one sighting with one key. |

### Boxes in CVAT

The detector makes pre-labels for each new video. Check and correct them in CVAT:

1. Import `data/cvat/<id>.zip` into the CVAT project in the "Ultralytics YOLO Detection 1.0" format.
   The task must have all extracted frames of the video.
2. Check each frame. Correct, add or delete the boxes.
3. Save the job.
4. Export the task in the "Ultralytics YOLO Detection 1.0" format, without images.

### Codes in the review app

The review app is a local web app. Start it for one video folder:

`uv run python scripts/review_codes.py data/codes/<id>`

The app listens on `127.0.0.1:8765`. To open it from another computer, add `--host <ip>`. To use
another port, add `--port <port>`. Open the URL that the script prints. The app shows the card crops of each sighting next to the
proposed code. It starts at the first sighting that is not checked. Use these keys:

| Key | Action |
|---|---|
| Enter | Keep the code in the field. An empty field marks a `code` or `partial` row as `unreadable`. |
| E | Edit the code. The field adds the dashes. Type `?` for each hidden character to mark the sighting `partial`. Escape leaves the field. |
| U | Mark the sighting `unreadable`. |
| N | Mark the sighting `no_card`. |
| R | Turn the crops by 180 degrees. |
| Left and right arrows | Go to the previous or the next sighting. |

Click a crop to show it large. The app writes each answer to `proposed_codes.csv` at once and sets
`checked=true`, so you can stop and continue later. The app refuses a code without the 3-4-3-3
format.

## Add a video to the detector dataset

1. Add the YouTube URL to `videos` in `src/moecodes/configs/data.yaml`.
2. Download the videos and extract the frames:
   `uv run python -m moecodes.data`
3. Make pre-labels for all frames of the new video:
   `uv run python -m moecodes.prelabel weights=<model.pt> video_id=<id>`
   On a computer without an NVIDIA GPU, add `device=cpu`. `score_threshold` in
   `src/moecodes/configs/prelabel.yaml` sets the minimum score of a pre-label box.
4. Check the boxes in CVAT. See [Boxes in CVAT](#boxes-in-cvat).
5. Make sure that `data/kaggle-dataset` has all videos of the current dataset version and the file
   `dataset-metadata.json`. The upload sends the full folder, so a missing video goes out of the
   dataset. If the folder is not complete, download the current version and its metadata:
   `uvx --with six kaggle datasets download michaelriedl/pokemon-code-cards-video-frames -p data/kaggle-dataset --unzip`
   `uvx --with six kaggle datasets metadata michaelriedl/pokemon-code-cards-video-frames -p data/kaggle-dataset`
6. Put the frames and the labels in the dataset folder:
   `uv run python scripts/add_cvat_video.py <export.zip> data/frames/<id> data/kaggle-dataset/frames`
7. Add the video to the table and the change list in `data/kaggle-dataset/dataset-metadata.json`.
8. Upload a new dataset version:
   `uvx --with six kaggle datasets version -p data/kaggle-dataset -r zip -m <msg>`

## Train the detector

1. Set the dataset version in `kaggle_dataset` in `src/moecodes/configs/train.yaml`.
2. Train: `uv run python -m moecodes.train`

The training downloads the dataset. The last 20% of the frames of each video (`val_fraction`) are the
validation frames. The model starts from the COCO weights of SSDLite MobileNetV3 with a new class
head. The training logs the loss and the mAP after each epoch, and it writes the weights to
`outputs/<date>/<time>/model.pt`.

The training also writes TensorBoard logs to the same folder: the loss of each step, and the learning
rate and the validation mAP of each epoch. Show them: `uv run tensorboard --logdir outputs`

- On average, frames with a code card are 25% of each batch (`positive_fraction`).
- The augmentation flips frames horizontally (`flip_probability`) and turns them by 180 degrees
  (`rotate_probability`).
- Each frame adds at least 30 negative boxes to the loss (`min_negatives`). Without this, the SSD loss
  does not learn from frames without a code card.

To change a value, give it on the command line, for example `uv run python -m moecodes.train epochs=50`.
The Pydantic models in `src/moecodes/config.py` check each value.

To test the detector on a video as the Nano runs it, export it and compare its sightings with the
labels:

1. Export the detector to `outputs/export`. Give the absolute path of the weights, because Hydra
   changes the working folder:
   `uv run python -m moecodes.export weights=$PWD/<model.pt> hydra.run.dir=outputs/export`
2. Run the detector stage from the repository root:
   `uv run python scripts/detect_onnx.py data/videos/<id>.mp4 <out_dir> outputs/export`
3. Compare the sightings with the labels. Use the `val_fraction` of the training run:
   `uv run python scripts/evaluate_sightings.py <out_dir>/<id>/detections.csv data/kaggle-dataset/frames data/videos <val_fraction>`

Do not add `--extra cpu` to these commands. On a computer with the `cu132` extra, it replaces the CUDA
PyTorch with the CPU PyTorch.

## Code reader

Do these steps to get the checked codes of a video:

1. Export the detector to `outputs/export`. See [Train the detector](#train-the-detector).
2. Export the code reader: `uv run --script scripts/export_paddleocr.py outputs/export 320 48 320`
3. Download the 720p video:
   `uv run yt-dlp -f "bv*[height<=720][vcodec^=avc1]" -S res,fps --no-playlist -o "data/videos720/%(id)s.%(ext)s" <url>`
4. Run the detector on the video. Run the command from the repository root, because the script reads
   `device/config.json`:
   `uv run python scripts/detect_onnx.py data/videos720/<id>.mp4 data/codes outputs/export`
   The detector stage deletes the folder `data/codes/<id>` before it writes. Thus it refuses a folder
   with a `proposed_codes.csv` file, because that file can have checked codes.
5. Read the codes from the repository root:
   `uv run python scripts/read_onnx.py data/codes/<id> outputs/export`
6. Propose the codes: `uv run python scripts/propose_codes.py data/codes/<id>`
   The script refuses to replace an existing `proposed_codes.csv`.
7. Check the codes in the review app. See [Codes in the review app](#codes-in-the-review-app).

To test a change of the code reader, read the codes again in a copy of the folder. The read stage
changes `detections.csv`, so do not run it on the checked folder:

1. Copy `data/codes/<id>/detections.csv` to a new folder `<run_dir>/<id>`, and link the `frames`
   folder into it.
2. Read the codes: `uv run python scripts/read_onnx.py <run_dir>/<id> outputs/export`
3. Compare the codes with the checked codes:
   `uv run python scripts/evaluate_codes.py <run_dir>/<id> data/codes/<id>`

The script prints these values:

- `exact_share` and `char_share`: the share of `code` sightings with the exact code, and the share of
  their correct characters.
- `unreadable`, `no_card` and `partial`: the number of sightings of each kind. `partial_matches`: the
  number of `partial` sightings with a read code that agrees with the visible characters.
- `false_codes`: the number of false codes. A false code is a code on an `unreadable` or `no_card`
  sighting, or a code that disagrees with the visible characters of a `partial` sighting. A `?` in
  the read code agrees with each character.
- `<group>_confidence`: the mean confidence of the read codes of each group.

## Deployment

The detector and the code reader run on the Jetson Nano 2GB developer kit. The program takes a
YouTube URL. It writes the frames with a code card, a CSV file with the boxes and their reads, and a
CSV file with one code for each sighting. See [`device/README.md`](device/README.md) for the export,
the setup of the Nano and the run.

## Development

```bash
uv run ruff check    # Lint the code.
uv run ruff format   # Format the code.
uv run ty check      # Check the types.
uv run pytest        # Run the tests.
```

CI runs the lint, `ruff format --check`, the type check and the tests. The type check and the tests use
the `cpu` extra. CI also runs the tests in `device/tests` with Python 3.6, because the code in
`device/` runs on the Nano.
