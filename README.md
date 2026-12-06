# moefoe-moecodes

Object detection deep learning model for detecting Pokemon TCG code cards.

## Data

The labeled frames are in the Kaggle dataset
[`michaelriedl/pokemon-code-cards-video-frames`](https://www.kaggle.com/datasets/michaelriedl/pokemon-code-cards-video-frames).
Each video in the dataset has every extracted frame (`frame_stride` in `data.yaml`), and each frame has
a checked YOLO label file.

Do these steps to add a video:

1. Add the YouTube URL to `videos` in `src/moecodes/configs/data.yaml`.
2. Download the videos and extract the frames:
   `uv run python -m moecodes.data`
3. Make pre-labels for all frames of the new video:
   `uv run python -m moecodes.prelabel weights=<model.pt> video_id=<id>`
4. Import `data/cvat/<id>.zip` into the CVAT project in the "Ultralytics YOLO Detection 1.0" format.
5. Check and correct the boxes of all frames in CVAT.
6. Export the CVAT task in the "Ultralytics YOLO Detection 1.0" format, without images.
7. Put the frames and the labels in the dataset folder:
   `uv run python scripts/add_cvat_video.py <export.zip> data/frames/<id> data/kaggle-dataset/frames`
8. Upload a new dataset version:
   `uvx --with six kaggle datasets version -p data/kaggle-dataset -r zip -m <msg>`
9. Set the new version in `kaggle_dataset` in `src/moecodes/configs/train.yaml`, and train:
   `uv run python -m moecodes.train`

## Code reader

The code reader uses the PP-OCRv5 mobile text detector and recognizer of PaddleOCR without more
training. Do these steps to get the checked codes of a video:

1. Download the 720p video:
   `uv run yt-dlp -f "bv*[height<=720][vcodec^=avc1]" -S res,fps --no-playlist -o "data/videos720/%(id)s.%(ext)s" <url>`
2. Run the detector on the video. Run the command from the repository root, because the script reads
   `device/config.json`:
   `uv run --extra cpu python scripts/detect_onnx.py <video> data/codes <export_dir>`
3. Export the code reader: `uv run --script scripts/export_paddleocr.py <export_dir> 320 48 320`
4. Read the codes from the repository root:
   `uv run --extra cpu python scripts/read_onnx.py data/codes/<id> <export_dir>`
5. Propose the codes: `uv run python scripts/propose_codes.py data/codes/<id>`
6. Check the proposed codes in the web app:
   `uv run python scripts/review_codes.py data/codes/<id>`. Open the URL that the script prints.
   For each sighting, keep or correct the code (Enter), or mark it `unreadable` (U) or `no_card` (N).
   The app writes each answer to `data/codes/<id>/proposed_codes.csv` at once.

To test a change of the code reader, read the codes again in a copy of the folder. The read stage
changes `detections.csv`, so do not run it on the checked folder:

1. Copy `data/codes/<id>/detections.csv` to a new folder `<run_dir>/<id>`, and link the `frames`
   folder into it.
2. Read the codes: `uv run --extra cpu python scripts/read_onnx.py <run_dir>/<id> <export_dir>`
3. Compare the codes with the checked codes:
   `uv run python scripts/evaluate_codes.py <run_dir>/<id> data/codes/<id>`

## Deployment

The detector and the code reader run on the Jetson Nano 2GB developer kit. The program takes a
YouTube URL. It writes the frames with a code card, a CSV file with the boxes and their reads, and a
CSV file with one code for each sighting. See [`device/README.md`](device/README.md) for the export, the setup
of the Nano and the run.
