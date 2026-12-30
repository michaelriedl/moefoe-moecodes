# Code card detection on the Jetson Nano

This folder has the code that runs on the Jetson Nano 2GB developer kit with JetPack 4.6
(Python 3.6, TensorRT 8.2). The program takes a YouTube URL or a video file. It writes the frames
with a code card and a `detections.csv` file with one row for each box. Then it reads the code of
each box and writes a `codes.csv` file with one code for each sighting.

The code in this folder must stay compatible with Python 3.6. It must not import `moecodes`.

## Export the models on the workstation

```bash
uv run python -m moecodes.export weights=$PWD/outputs/<run>/model.pt hydra.run.dir=outputs/export
uv run --script scripts/export_paddleocr.py outputs/export
```

The detector export writes `model.onnx`, `anchors.npy` and `model.json` to `outputs/export`. The
code reader export writes `det.onnx`, `rec.onnx` and `rec_keys.txt`. These are the PP-OCRv5 mobile
text detector and recognizer of PaddleOCR. The export uses the input sizes `det_size` and `rec_size`
of `config.json`.

## Set up the Jetson Nano

1. Copy the package, `config.json` and the export files to `~/moecodes` on the Nano:

   ```bash
   ssh <nano> mkdir -p moecodes
   scp -r device/moecodes_device device/config.json <nano>:~/moecodes/
   scp outputs/export/{model.onnx,anchors.npy,model.json} <nano>:~/moecodes/
   scp outputs/export/{det.onnx,rec.onnx,rec_keys.txt} <nano>:~/moecodes/
   ```

   To update the code later, do the second command again. Do not copy the `device` folder itself:
   if `~/moecodes` exists, scp puts it in `~/moecodes/device`, and the old code continues to run.

2. Install NumPy and PyCUDA into `~/moecodes/lib`. This keeps them apart from the system NumPy
   1.13 of JetPack. pip 9 from Ubuntu 18.04 cannot use the NumPy wheel
   for the Nano and builds NumPy from source, so upgrade pip first. pip 21.3.1 is the last
   version for Python 3.6. NumPy 1.19.5 stops with "Illegal instruction" on the Nano, so use
   1.19.4. PyCUDA 2020.1 is the last version that builds for Python 3.6 on the Nano, and it needs
   the CUDA compiler in the `PATH`. The PyCUDA build needs the NumPy in `lib`.

   ```bash
   sudo apt install python3-pip python3-dev libzbar0
   python3 -m pip install --user --upgrade pip==21.3.1
   cd ~/moecodes
   python3 -m pip install --target lib numpy==1.19.4
   export PATH=/usr/local/cuda/bin:$PATH
   PYTHONPATH=lib python3 -m pip install --target lib pycuda==2020.1
   ```

3. Download the yt-dlp binary and the Deno binary for the Nano. yt-dlp needs Deno, a JavaScript
   runtime, to get all video formats from YouTube.

   ```bash
   cd ~/moecodes
   wget https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux_aarch64
   chmod +x yt-dlp_linux_aarch64
   wget https://github.com/denoland/deno/releases/latest/download/deno-aarch64-unknown-linux-gnu.zip
   python3 -m zipfile -e deno-aarch64-unknown-linux-gnu.zip . && chmod +x deno
   rm deno-aarch64-unknown-linux-gnu.zip
   ```

4. Make sure that the Nano has swap. Run `free -h`. If the `Swap` line shows 0, make a 4 GB swap
   file:

   ```bash
   sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
   sudo mkswap /swapfile && sudo swapon /swapfile
   ```

5. Build the TensorRT engines of the card detector, the text detector and the recognizer. The
   recognizer build takes about 30 minutes.

   ```bash
   /usr/src/tensorrt/bin/trtexec --onnx=model.onnx --saveEngine=model.engine --fp16 --workspace=256
   /usr/src/tensorrt/bin/trtexec --onnx=det.onnx --saveEngine=det.engine --fp16 --workspace=256
   /usr/src/tensorrt/bin/trtexec --onnx=rec.onnx --saveEngine=rec.engine --fp16 --workspace=256
   ```

## Run the pipeline

Run the commands in `~/moecodes`. The paths in `config.json` are relative to this folder. Set
`PYTHONPATH=lib` in each command, so that Python finds NumPy and PyCUDA in `lib`. Each command reads
`config.json`. To use another file, add `--config <path>`.

```bash
PYTHONPATH=lib python3 -m moecodes_device https://youtu.be/<id> --out-dir output
```

The program runs two stages, each in its own process. The detector stage writes
`output/<id>/frames/*.jpg` and `output/<id>/detections.csv`. It logs the number of frames, the speed
in frames per second and the number of sightings. A sighting is one code card in the video. To record
the memory use, run `tegrastats` in a second terminal.

The read stage first reads the QR code of each box with zbar. The `libzbar0` package of JetPack has
zbar. A box with a QR code gets its code, and a sighting with QR codes gets the code with the most QR
reads. For the other boxes, the read stage finds the text lines in each box and reads each line two
times: as it is and turned by 180 degrees. A read with 13 characters of the code alphabet is a full read. A read with hidden characters is a
partial read when it has two or more dash groups that fit the 3-4-3-3 groups of a code in only one position. The stage
adds the `code` and `code_confidence` columns of the best read to `detections.csv`. It also writes
`output/<id>/codes.csv` with the columns `video_id`, `sighting`, `code`, `confidence` and `reads`.

- With QR reads, the `code` is the QR code with the most reads. The `confidence` is its share of the
  QR reads, and `reads` is the number of QR reads.
- Else with full reads, the `code` is the full read with the largest score sum of the sighting. The
  `confidence` is its share of all scores, and `reads` is the number of full reads.
- Without full reads, the partial reads vote for each position. A position is `?` when fewer than
  half of the partial reads show it, for example `J7N-HGWV-DG9-TX?`. The `confidence` is the mean
  share of the visible characters, and `reads` is the number of partial reads.
- The `code` is empty when the sighting has no QR read, no full read and no partial read, or when no
  position is in half of the partial reads.

To run only one stage, use these commands:

```bash
PYTHONPATH=lib python3 -m moecodes_device.detect videos/<id>.mp4 --out-dir output
PYTHONPATH=lib python3 -m moecodes_device.read output/<id>
```

If yt-dlp does not work on the Nano, download the video on another computer with the same format
(`-f "bv*[height<=720][vcodec^=avc1]" -S res,fps`). Copy the file to the Nano, then give its path
instead of the URL.

## Configuration

`config.json` has these values:

- `max_height`: maximum video height for the download.
- `score_threshold`: minimum score of a code card box.
- `max_gap_seconds`: a longer time between two frames with a code card starts a new sighting.
- `jpeg_quality`: JPEG quality of the saved frames.
- `capture_pipeline`: GStreamer pipeline that decodes the video in hardware.
- `ytdlp_options`: other yt-dlp options. The default forces IPv4 and waits between the YouTube
  requests, so that YouTube does not block the IP address with its bot check.
- `ytdlp`, `deno`, `video_dir`, `engine`, `anchors` and `model_info`: paths of the files.
- `det_engine`, `rec_engine` and `rec_keys`: paths of the code reader files.
- `det_size`: side of the square text detector input. `rec_size`: recognizer input `[height, width]`.
  The code reader export reads them. After a change, export and build the engines again.
- `qr_width`: width in pixels of the card crop for the QR decoder. `qr_padding`: added space on each
  side of the box for the QR decoder, as a part of the box size.
