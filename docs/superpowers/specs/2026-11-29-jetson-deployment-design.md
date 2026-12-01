# Design: code card detection on the Jetson Nano 2GB

Date: 2026-11-29

## Intent

The user wants the Jetson Nano to find the code cards in a Pokemon card opening video on YouTube.
The input is one video URL. The output is the frames that show a code card, and a CSV file.

A later stage adds text detection and OCR (optical character recognition, a model that reads text).
The OCR stage reads the code from the frames and adds a `code` column to the CSV. Then another
program tries each code to find out if it is still available to claim. This design covers only
the detection stage. The detection stage must give the OCR stage the best possible frames.

## Goals

- Run on the Jetson Nano 2GB developer kit: JetPack 4.6, Python 3.6, TensorRT 8.2, and 2 GB of
  memory that the CPU and the GPU share.
- Take one YouTube URL and download the video at 720p and 60 fps.
- Detect the code cards with a TensorRT engine of the trained SSDLite model.
- Group the frames with a code card into sightings. A sighting is one code card in the video,
  from the first frame to the last frame that shows it.
- Save each frame of each sighting as a JPEG file, and write one CSV row for each box.

## Non-goals

- Text detection, OCR, QR code decoding, and the program that claims the codes. These come later.
- Live streams and real-time processing. The pipeline processes a downloaded video.
- DeepStream, INT8 quantization, and a batch size larger than 1.
- Retraining the model at 720p. If the acceptance shows missed code cards, a separate project
  retrains the model (user decision).
- A maximum run time and speed optimization. Build the simple version and measure its speed
  (user decision).
- More than one video in a run. To process more videos, run the pipeline once for each URL.
- Training on the Jetson Nano.

## Anti-goals

The work fails, even if it runs, if any of these is true:

- The device code imports training code or configuration code from `moecodes`.
- The device post-processing gives different boxes than `SSD.postprocess_detections` for the same
  head outputs (see Tests for the tolerance).
- The device code has magic numbers. Tunable values go in a config file. Fixed values get a comment.
- One video goes through a different code path than another video.

## Constraints

- **Python 3.6 on the device.** yt-dlp needs Python 3.9 or later. Use the standalone
  `yt-dlp_linux_aarch64` binary, which includes its own Python.
- **No AV1 decoder on the Nano.** YouTube gives 720p60 as H.264 (`avc1`), VP9 and AV1. Select
  the H.264 stream with the highest height up to `max_height`, and then the highest frame rate.
  An example format is `bv*[height<=720][vcodec^=avc1]` with the sort `res,fps`. This is one rule
  for all videos: a video without 720p60 gets its best H.264 stream, for example 720p30.
- **2 GB of shared memory.** Decode the video in hardware with GStreamer `nvv4l2decoder` through
  the JetPack OpenCV. Keep one frame in memory at a time. Do not use a framework with a large
  memory footprint.
- **TensorRT 8.2.** It does not convert the torchvision SSD post-processing well (box decoding,
  NMS and dynamic shapes). Export only the backbone and the head to ONNX, with a static input of
  `1x3x320x320` and opset 11. Build the engine on the Nano with `trtexec --fp16`.

## Height study (done)

The study compared the same 10 labeled code cards at 360p, 480p, 720p and 1080p.

- At 360p, the code of a large card that is held still is readable. At 720p, the characters have
  sharper edges, so the OCR has more margin.
- Motion blur makes small or moving cards unreadable at all heights.
- 1080p is not visibly better than 720p, but it costs 1.6 times the file size and 2.25 times the pixels.
- 720p and 1080p have 60 fps, but 360p has 30 fps. The user said that at 30 fps, sometimes only
  one frame shows a sharp code. At 60 fps, a sighting has twice as many frames.

Decision (user): 720p at 60 fps. The height is a config value.

## Approaches

1. **One Python 3.6 program on the Nano (selected by the user).** yt-dlp binary, then OpenCV with
   GStreamer hardware decoding, then the TensorRT engine, then NumPy post-processing, then the
   grouping into sightings and the output. This approach uses few processes and little memory.
   The post-processing and the grouping are plain NumPy and Python code, so tests run on the
   workstation and in CI.
2. **DeepStream.** It is faster, but it needs a C++ parser for the SSD outputs and much
   configuration. It also uses much of the 2 GB. The pipeline does not need the speed.
3. **Stream the video without a download.** This saves space on the SD card. But YouTube streams
   change often, and a lost connection stops a run in the middle of a video.

## Design

### Output (decided by the user: option B, sightings)

For each run, the output folder `<out_dir>/<video_id>/` holds:

- `frames/<video_id>_<frame:06d>.jpg`: the full 720p frame for each frame of each sighting.
- `detections.csv`: one row for each box, with the columns
  `video_id, sighting, frame, time_s, x1, y1, x2, y2, score`.
  - `sighting` is a number that starts at 0 and counts up in video order.
  - `frame` is the index of the frame in the 60 fps video.
  - `time_s` is the time of the frame in seconds.
  - `x1, y1, x2, y2` are pixel coordinates in the 720p frame.

The OCR stage later reads every frame of a sighting and takes the code that it reads most often.

### Sightings

The pipeline processes every frame. A frame with at least one box above `score_threshold` is a
positive frame. Consecutive positive frames make one sighting. A gap of up to `max_gap_seconds`
without a box does not end a sighting. The gap is in seconds, and `time_s` comes from the frame
rate of the video, so 30 fps and 60 fps videos get the same rule. This gap stops one missed frame (for example, a
blurred frame) from splitting a sighting into two. The frames in a gap are not saved, because they
have no box.

If two code cards are in the frame at the same time, they are in the same sighting. The OCR stage
handles this case later.

### Workstation: `moecodes.export`

A new Hydra entry point, with `configs/export.yaml` and an `ExportConfig` Pydantic model:

- It loads the trained weights (`weights`) into `build_model()`.
- It writes `model.onnx` with a wrapper that gives the raw head outputs: `cls_logits` with the
  shape `(1, N, 2)` and `bbox_regression` with the shape `(1, N, 4)`. N is the number of anchors.
- It writes `anchors.npy`, the `(N, 4)` anchors of the model for a `320x320` input.
- It writes `model.json` with the values that the device needs to match the torchvision model:
  input size, `image_mean`, `image_std`, `box_coder` weights, `nms_thresh` and `topk_candidates`.
  The export reads these values from the model, so the device cannot get values that differ from
  the training.

### Device: `device/` folder

The device code goes in a top-level `device/` folder, separate from `src/moecodes`. It uses only
the Python 3.6 standard library, NumPy, OpenCV (JetPack build), TensorRT and PyCUDA.

- `config.json`: the tunable values: `max_height` (720), `score_threshold`, `max_gap_seconds`, and the paths of the engine, the anchors and `model.json`.
- Download: run the yt-dlp binary with the format from the constraints. The program also accepts
  the path of a video file instead of a URL. This is a fallback for a failed download on the Nano,
  and it makes tests easy.
- Decoding: an OpenCV `VideoCapture` with a GStreamer pipeline that uses `nvv4l2decoder`.
- Pre-processing: BGR to RGB, resize to `320x320` (bilinear, the same as torchvision), scale to
  [0, 1], then normalize with `image_mean` and `image_std` from `model.json`.
- Inference: the TensorRT engine with one input buffer and two output buffers, made one time.
- Post-processing (NumPy): softmax, box decoding with the anchors and the `box_coder` weights,
  `topk_candidates`, NMS with `nms_thresh`, then scale the boxes to the frame size. This must
  give the same result as the torchvision `SSD.postprocess_detections`.
- Grouping into sightings, the JPEG output and the CSV output.
- `README.md`: the setup on the Nano (packages, yt-dlp binary, swap, `trtexec` command) and the
  command that runs the pipeline.

The device code does not use Hydra or Pydantic. They are not available for Python 3.6 in the
versions that the workstation uses, and the device code must not import configuration code. A JSON
file and `argparse` replace them.

### Tests

- Workstation: for some dataset frames, the device post-processing on the ONNX outputs (with
  onnxruntime) gives the same boxes and scores as `SSD.postprocess_detections` on the torch head
  outputs. The tolerance is 1e-3 pixels for the boxes and 1e-4 for the scores.
- The full pipeline (OpenCV resize, hardware decoder, FP16 engine) is not compared box by box. Its
  effect shows in the acceptance results on the Nano.
- Workstation and CI: grouping into sightings, including the gap rule and the sighting numbers.
- CI runs the device tests in a Python 3.6 container, so that 3.6 syntax errors fail the build.

### Acceptance on the Nano

Run the pipeline on the two dataset videos (`10HN3SMforI`, `XI9Tpc6BCfs`) at 720p60:

- Use only the validation part of each video (the last `val_fraction` of the frames). The model
  trained on the rest, so only this part gives a fair result.
- Report the share of labeled code cards that are in a sighting. To compare, change the frame
  numbers of the dataset (30 fps) to times.
- Report the number of sightings with no labeled code card (false sightings).
- These are measurements, not a pass or fail gate (user decision).
- Report the processing speed in frames per second and the peak memory (from `tegrastats`).

## Risks to check first

1. **yt-dlp on the Nano.** The aarch64 binary must run with the glibc of Ubuntu 18.04. YouTube
   downloads now also need a JavaScript runtime (for example deno) for some videos. If the
   download does not work on the Nano, use the file input fallback.
2. **Engine build in 2 GB.** `trtexec` can run out of memory. Enable swap and limit the workspace.
3. **PyCUDA.** JetPack 4.6 does not include PyCUDA. It must be built on the Nano with pip.

## Left to the builder

- The default values of `score_threshold` and `max_gap_seconds`. Start with the prelabel value of
  `score_threshold` (0.5), and with `max_gap_seconds` equal to 0.1.
- The JPEG quality, and the names inside the device folder.
- The way that the CI job installs NumPy for Python 3.6.

## Calls made by Claude (for the user to check)

- Save the full 720p frames, not only the code card areas. This is easier to check and gives the
  OCR stage all the information. It costs more space on the SD card.
- Use a JSON config and `argparse` on the device, instead of Hydra and Pydantic.
- Accept a local video file as input as well as a URL.
- Process every frame. There is no frame stride on the device.
- Put the device code in a top-level `device/` folder.
- A video without 720p60 H.264 gets its best H.264 stream up to `max_height`, by the same rule as
  all other videos. The sighting gap is in seconds, so it does not depend on the frame rate.
- The post-processing test compares only the NumPy post-processing with the torchvision
  post-processing, for the same head outputs.
- Add the `onnx` and `onnxruntime` packages to the workstation dependencies for the export.
