# Design: code reader for the code card sightings

Date: 2026-11-30

## Intent

The detector on the Jetson Nano finds the code cards in a video. It saves the frames of each
sighting and writes the boxes to `detections.csv`. A sighting is one code card in the video, from
the first frame to the last frame that shows it. This design adds the next stage: read the code on
each code card.

The code reader runs after the detector, only on the saved sighting frames and only inside the
card boxes. This keeps the memory use low and the number of images small (user intent). The
detector already uses about 1.5 GB of the 2 GB on the Nano, so the two stages must not use the
memory at the same time.

The output is a best guess of the code for each sighting, with a confidence value (user decision).
A later program tries the codes to find out if they are still available to claim.

## Goals

- Read the code of each sighting. A code has 13 letters and digits in the groups 3-4-3-3, for
  example `J7N-HGWV-DG9-TXJ`.
- Give a best guess and a confidence value for each sighting, and a read and a confidence value
  for each box.
- Run on the Jetson Nano 2GB with the same constraints as the detector: JetPack 4.6, Python 3.6,
  TensorRT 8.2, 2 GB of shared memory.
- Give one end-to-end command that takes a YouTube URL or a video file and writes the codes. The
  code reader can also run alone on the output folder of an earlier detector run.
- Make the code labels with a bootstrap: a pretrained OCR model (optical character recognition, a
  model that reads text) proposes a code for each sighting, and the user checks it.

## Non-goals

- QR code decoding. The user says that a hand almost always covers the QR code.
- Two code cards in one sighting. Each box keeps its own read in `detections.csv`, so no
  information is lost. But the vote for the sighting assumes one code.
- The program that claims the codes.
- Speed optimization and a maximum run time. Build the simple version and measure its speed.
- Changes to the detector model or its training.

## Anti-goals

The work fails, even if it runs, if any of these is true:

- The device code imports training code or configuration code from `moecodes`.
- The device code has magic numbers. Tunable values go in a config file. Fixed values get a comment.
- One video goes through a different code path than another video.
- The detector and the code reader models are in the memory at the same time.
- The validation result counts codes that the recognizer saw in training. The recognizer can learn
  a few dozen codes by heart, and then the result does not show if it can read.
- The recognizer training uses horizontal flips. A flip makes mirror text.

## Constraints

- All constraints of `2026-11-29-jetson-deployment-design.md` apply: Python 3.6 on the device,
  NumPy and OpenCV only for the processing, TensorRT engines built on the Nano with
  `trtexec --fp16`, static input shapes, ONNX opset 11.
- The Kaggle dataset frames are 360p at a stride of 5. The device reads 720p at 60 fps. The code
  text is small, so the code reader trains on the 720p frames that the device pipeline saves.
- The code line is often skewed and upside down. An upright box around it also contains other
  text lines.

## Approaches

1. **Own small models: a corner model and a recognizer (selected by the user).** The corner model
   finds the 4 corners of the code line in the card crop. A perspective warp makes a straight,
   upright strip. A CRNN recognizer reads the strip. Both models train in PyTorch with the current
   tools and have static inputs for TensorRT 8.2.
2. **Pretrained PaddleOCR on the Nano.** It needs no training at first. But it adds three models
   with dynamic input shapes, NumPy ports of their post-processing, and a second framework for
   fine-tuning. It stays as the bootstrap tool on the workstation only.
3. **QR decoding only.** It needs no model, but a hand almost always covers the QR code (user).

Two ways to handle the skewed code line were compared:

- **A. Corner model (selected by the user).** The user labels the code line as a 4-point polygon in
  reading order. The point order also gives the orientation, so the warp turns upside-down cards
  upright. The recognizer then reads each strip one time.
- **B. A spatial transformer in the recognizer.** It needs no polygon labels. But the code line is a
  small part of the card crop, with other text lines near it. With little data, it often learns
  the wrong warp.

An earlier idea was a second detector class `code_text`. The corner model replaces it, so the
detector does not change.

## Design

### Data flow on the device

```
video ─► detector stage (unchanged) ─► frames/*.jpg + detections.csv
                                              │
        code reader stage (own process) ◄─────┘
        for each box: crop the card ─► corner model ─► warp to strip ─► recognizer ─► read + confidence
        for each sighting: vote ─► codes.csv, and code columns in detections.csv
```

### Card crop

The code reader crops each box from the saved 720p frame, with a margin around the box. It
resizes the crop to the static input size of the corner model. The margin and the input size are
config values.

### Corner model

- Input: the card crop.
- Output: 8 numbers, the `x, y` of the 4 corners of the code line in reading order (top-left,
  top-right, bottom-right, bottom-left of the text), relative to the crop.
- Model: a small torchvision backbone with ImageNet weights and a linear head. The loss is a
  smooth L1 loss on the corner coordinates.
- Training augmentation: rotation by any angle, scale, shift, blur, brightness and JPEG noise. A
  rotation moves the points, and the points keep their order. No flips.
- Frames without a labeled polygon (the code is not visible) do not go into the corner training.

### Warp

A perspective warp (`cv2.getPerspectiveTransform` and `cv2.warpPerspective`) maps the 4 corners
to a straight strip of a fixed size. The first corner goes to the top-left of the strip, so the
text is upright. The strip size is a config value.

### Recognizer

- Input: the strip, grayscale, with a static size.
- Model: a CRNN (a convolutional network, then a recurrent network over the strip width) with a
  CTC loss (a loss that does not need the position of each character).
- Output: the class probabilities for each column. The classes are the code characters and the
  CTC blank. The alphabet is not known yet (user). Start with A–Z and 0–9. After the first checked
  codes, compare this alphabet with the characters that occur. The alphabet is a config value,
  and the export writes it to the info file. The target is the 13 characters without the dashes.
- Decoding on the device: greedy CTC decoding in NumPy. The read of a box is the decoded text. Its
  confidence is the product of the maximum probabilities of its characters.
- A read that does not have 13 characters gets a confidence of 0 and does not go into the vote.

### Synthetic strips

The recognizer also trains on synthetic strips with random codes. They stop the recognizer from
learning the few real codes by heart. A script renders random 3-4-3-3 codes with a freely licensed
font that looks like the card font. It adds the same kinds of noise that the real strips have:
blur, perspective, contrast, noise and JPEG compression. The share of synthetic strips in each
batch is a config value.

### Vote for each sighting

For each sighting, the vote adds the probability of each character at each of the 13 positions
over all valid reads. The best guess takes the character with the largest sum at each position.
The confidence of the sighting is the mean over the positions of the winning share of the sum. A
sighting without a valid read gets an empty code and a confidence of 0.

### Output

In the output folder `<out_dir>/<video_id>/`:

- `detections.csv` gets two more columns: `code` and `code_confidence`, the read of each box.
- `codes.csv`: one row for each sighting, with the columns
  `video_id, sighting, code, confidence, reads`. `code` has the dashes, `reads` is the number of
  valid reads in the vote.

### Device commands

- `python3 -m moecodes_device <url> --out-dir output` runs the detector stage and then the code
  reader stage. Each stage runs in its own child process, one after the other. The operating
  system then frees all memory of the detector stage, also its CUDA context.
- `python3 -m moecodes_device.read output/<video_id>` runs only the code reader stage on an earlier
  output folder.
- `config.json` gets the paths of the two new engines and their info files, the crop margin and
  the batch size of the code reader, if there is one.

### Workstation: data and training

The labeled data for a video is made in these steps:

1. Run the device pipeline on the video. On the workstation, use a `detect` function with
   onnxruntime and the device pre-processing and post-processing. This gives the 720p sighting
   frames and `detections.csv`, the same as on the Nano.
2. Propose the codes: a script runs PaddleOCR on the card crops of each sighting. It keeps the reads
   that match the 3-4-3-3 format and writes a vote to `codes.csv`. The script declares PaddleOCR as
   an inline dependency (PEP 723) and runs with `uv run --script`, so PaddleOCR does not go into
   the project environment.
3. The user checks the code of each sighting and corrects `codes.csv`. For this, the script also
   writes one contact sheet image for each sighting with some card crops and the proposed code.
   The checked `codes.csv` has a `kind` column with one of three values: `code` (the code is
   known), `unreadable` (a real code card, but nobody can read the code) and `no_card` (a false
   sighting). Only `code` rows have a code.
4. Label the code line polygons in CVAT on the sighting frames (user decision for the rules):
   - Draw a polygon on each frame where the code line is in view, also when it is blurred or
     partly covered. The corner model trains on all frames with a polygon.
   - Set the per-frame attribute `readable` only when a person can read all 13 characters. Only
     `readable` strips train and validate the recognizer.

   For the first video, the user draws
   them by hand. CVAT tracks interpolate the polygons between key frames. After the first corner
   model, a prelabel command proposes the polygons, and the user corrects them.
5. Export the CVAT task and put the frames, the polygons, the `readable` attribute and
   `codes.csv` in the code reader dataset folder.
6. Upload a new version of the code reader dataset. This is a new, private Kaggle dataset, separate
   from the detector dataset (user decision). It stays private because `codes.csv` has codes that
   someone can possibly still claim.

Two new Hydra entry points train the models: `moecodes.train_corners` and
`moecodes.train_reader`, each with a YAML config and a Pydantic model. The export entry point gets
an option, or a new entry point, for the ONNX export of the two models and their info files
(input sizes, normalization values, alphabet).

### Validation

- Split each video by sighting: the last `val_fraction` of the sightings are the validation set.
  Each sighting has one code, so the validation codes are codes that the recognizer did not see.
  If a validation code also occurs in a training sighting, remove that sighting from validation.
- Corner model: the mean corner error in pixels of the crop.
- Recognizer: the share of exact reads on the validation strips that are `readable`.
- End to end: the share of validation `code` sightings where the best guess equals the checked
  code, and the share of correct characters. Report `unreadable` and `no_card` sightings as
  separate counts, with their confidence values. Also report how the sighting confidence relates to these
  results.

### Tests

- Workstation: the device NumPy CTC decoding and the vote give the expected result for known
  probabilities.
- Workstation: the device warp makes an upright strip from 4 corners in reading order, also for an
  upside-down quadrilateral.
- Workstation: the device code reader stage gives the same reads as the PyTorch models for some
  dataset crops, with onnxruntime.
- CI runs the device tests in the Python 3.6 container.

### Acceptance on the Nano

Run the end-to-end command on the two dataset videos at 720p60. The Nano sightings can differ a
little from the workstation sightings, so match them to the checked codes by frame time. Report the share of validation
sightings with a correct best guess, the speed of the code reader stage, and the peak memory of
each stage. These are measurements, not a pass or fail gate.

## Risks to check first

1. **Polygon point order in CVAT.** The CVAT export must keep the order in which the user drew the
   points. Check this with one exported polygon before the labeling starts.
2. **PaddleOCR on the workstation.** Check that it installs with `uv run --script` for the
   workstation Python version.
3. **Number of codes.** The two videos may have only a few dozen codes. If the validation result is
   poor, label more videos before a change of the models.

## Left to the builder

- The backbone of the corner model, the input sizes, the strip size and the crop margin.
- The CRNN layers and the size of the model.
- The font and the noise values of the synthetic strips.
- The format of the code reader dataset folder.
- The exact names of the new modules, scripts and config values.

## Calls made by Claude (for the user to check)

- The code reader trains on the 720p frames from the device pipeline, not on the 360p Kaggle frames.
- The code reader stage runs in its own process for the memory.
- The CSV gets the read of each box, and `codes.csv` gets the vote for each sighting.
- A read with a length other than 13 characters gets a confidence of 0.
- PaddleOCR runs as an inline script dependency and does not go into the project.
- The validation split is by sighting, so the validation codes are new codes.
- Two code cards in one sighting are a non-goal.
- The checked `codes.csv` marks each sighting as `code`, `unreadable` or `no_card`.
- Validation drops a sighting whose code also occurs in training.
