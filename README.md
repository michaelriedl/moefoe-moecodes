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

## Code reader data

The code reader needs the checked codes and the code line polygons of each video.
Do these steps to add a video:

1. Download the 720p video:
   `uv run yt-dlp -f "bv*[height<=720][vcodec^=avc1]" -S res,fps --no-playlist -o "data/videos720/%(id)s.%(ext)s" <url>`
2. Run the detector on the video. Run the command from the repository root, because the script reads
   `device/config.json`:
   `uv run --extra cpu python scripts/detect_onnx.py <video> data/codes <export_dir>`
3. Propose the codes: `uv run --script scripts/propose_codes.py data/codes/<id>`
4. Check the proposed codes in the web app:
   `uv run python scripts/review_codes.py data/codes/<id>`. Open the URL that the script prints.
   For each sighting, keep or correct the code (Enter), or mark it `unreadable` (U) or `no_card` (N).
   The app writes each answer to `data/codes/<id>/proposed_codes.csv` at once.
5. Label the `code_line` polygons in CVAT. Draw a polygon on each frame where the code line is in view.
   Start at the top-left corner of the text and follow the reading order. Set `readable` only when you
   can read all 13 characters.
6. Export the CVAT task in the "CVAT for images 1.1" format.
7. Put the data in the dataset folder:
   `uv run python scripts/add_code_video.py <export.zip> data/codes/<id> data/code-dataset/frames`
8. Upload a new version of the private dataset:
   `uvx --with six kaggle datasets version -p data/code-dataset -r zip -m <msg>`

After you label the first video, train the corner model to pre-label the next videos.
Do these steps for each new video, before step 5:

1. Train the corner model: `uv run python -m moecodes.train_corners kaggle_dataset=<owner/dataset>`
2. Make the polygon pre-labels:
   `uv run python -m moecodes.prelabel_corners video_dir=data/codes/<id> corner_dir=<run> out_path=data/cvat/<id>_corners.zip`
3. Import the zip file into the CVAT task. Use the "CVAT 1.1" format.
4. Correct the polygons. Set `readable` as in step 5.

## Train and export the code reader

Run these commands from the repository root, because `font_path` is relative.

1. Train the corner model: `uv run python -m moecodes.train_corners kaggle_dataset=<owner/dataset/versions/N>`
2. Train the recognizer: `uv run python -m moecodes.train_reader kaggle_dataset=<owner/dataset/versions/N>`
3. Export both models to ONNX:
   `uv run --extra cpu python -m moecodes.export_reader corner_dir=<run> reader_dir=<run>`

To test the code reader, read the validation videos and compare the codes with the checked codes:

1. Read the codes of one detector output folder:
   `uv run --extra cpu python scripts/read_onnx.py <video_out_dir> <export_dir>`
2. Compare the codes with the checked codes. Use the `val_fraction` of the training run:
   `uv run --extra cpu python scripts/evaluate_codes.py <video_out_dir> data/code-dataset/frames <val_fraction>`

## Deployment

The detector and the code reader run on the Jetson Nano 2GB developer kit. The program takes a
YouTube URL. It writes the frames with a code card, a CSV file with the boxes and their reads, and a
CSV file with one code for each sighting. See [`device/README.md`](device/README.md) for the export, the setup
of the Nano and the run.
