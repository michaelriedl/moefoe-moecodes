# Code card detection on the Jetson Nano

This folder has the code that runs on the Jetson Nano 2GB developer kit with JetPack 4.6
(Python 3.6, TensorRT 8.2). The program takes a YouTube URL or a video file. It writes the frames
with a code card and a `detections.csv` file with one row for each box. Then it reads the code of
each box and writes a `codes.csv` file with one code for each sighting.

The code in this folder must stay compatible with Python 3.6. It must not import `moecodes`.

## Export the models on the workstation

```bash
uv run python -m moecodes.export weights=$PWD/outputs/<run>/model.pt hydra.run.dir=outputs/export
uv run --extra cpu python -m moecodes.export_reader corner_dir=$PWD/outputs/<corner_run> \
    reader_dir=$PWD/outputs/<reader_run> hydra.run.dir=outputs/export
```

The detector export writes `model.onnx`, `anchors.npy` and `model.json` to `outputs/export`. The
code reader export writes `corners.onnx`, `corners.json`, `reader.onnx` and `reader.json`.

## Set up the Jetson Nano

1. Copy this folder and the export files to the Nano:

   ```bash
   scp -r device <nano>:~/moecodes
   scp outputs/export/{model.onnx,anchors.npy,model.json} <nano>:~/moecodes
   scp outputs/export/{corners.onnx,corners.json,reader.onnx,reader.json} <nano>:~/moecodes
   ```

2. Install NumPy and PyCUDA on the Nano. pip 9 from Ubuntu 18.04 cannot use the NumPy wheel
   for the Nano and builds NumPy from source, so upgrade pip first. pip 21.3.1 is the last
   version for Python 3.6. NumPy 1.19.5 stops with "Illegal instruction" on the Nano, so use
   1.19.4. PyCUDA 2020.1 is the last version that builds for Python 3.6 on the Nano, and it needs
   the CUDA compiler in the `PATH`.

   ```bash
   sudo apt install python3-pip python3-dev
   python3 -m pip install --user --upgrade pip==21.3.1
   python3 -m pip install --user numpy==1.19.4
   export PATH=/usr/local/cuda/bin:$PATH
   python3 -m pip install --user pycuda==2020.1
   ```

3. Download the yt-dlp binary for the Nano:

   ```bash
   cd ~/moecodes
   wget https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux_aarch64
   chmod +x yt-dlp_linux_aarch64
   ```

4. Make sure that the Nano has swap. Run `free -h`. If the `Swap` line shows 0, make a 4 GB swap
   file:

   ```bash
   sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
   sudo mkswap /swapfile && sudo swapon /swapfile
   ```

5. Build the TensorRT engines of the detector, the corner model and the recognizer. This takes
   some minutes.

   ```bash
   /usr/src/tensorrt/bin/trtexec --onnx=model.onnx --saveEngine=model.engine --fp16 --workspace=256
   /usr/src/tensorrt/bin/trtexec --onnx=corners.onnx --saveEngine=corners.engine --fp16 --workspace=256
   /usr/src/tensorrt/bin/trtexec --onnx=reader.onnx --saveEngine=reader.engine --fp16 --workspace=256
   ```

## Run the pipeline

Run the commands in `~/moecodes`. The paths in `config.json` are relative to this folder.

```bash
python3 -m moecodes_device https://youtu.be/<id> --out-dir output
```

The program runs two stages, each in its own process. The detector stage writes
`output/<id>/frames/*.jpg` and `output/<id>/detections.csv`. It logs the number of frames, the speed
in frames per second and the number of sightings. A sighting is one code card in the video. To record
the memory use, run `tegrastats` in a second terminal.

The read stage reads the code of each box. It adds the `code` and `code_confidence` columns to
`detections.csv`. It also writes `output/<id>/codes.csv` with the columns `video_id`, `sighting`,
`code`, `confidence` and `reads`. `reads` is the number of reads with 13 characters. The `code` is
empty when no read has 13 characters.

To run only one stage, use these commands:

```bash
python3 -m moecodes_device.detect videos/<id>.mp4 --out-dir output
python3 -m moecodes_device.read output/<id>
```

If yt-dlp does not work on the Nano, download the video on another computer with the same format
(`-f "bv*[height<=720][vcodec^=avc1]" -S res,fps`). Copy the file to the Nano, then give its path
instead of the URL.

## Configuration

The crop margin, the model input sizes and the alphabet come from `corners.json` and `reader.json`.
These are the training values. They do not come from `config.json`.

`config.json` has these values:

- `max_height`: maximum video height for the download.
- `score_threshold`: minimum score of a code card box.
- `max_gap_seconds`: a longer time between two frames with a code card starts a new sighting.
- `jpeg_quality`: JPEG quality of the saved frames.
- `capture_pipeline`: GStreamer pipeline that decodes the video in hardware.
- `ytdlp`, `video_dir`, `engine`, `anchors` and `model_info`: paths of the files.
- `corner_engine`, `corner_info`, `reader_engine` and `reader_info`: paths of the code reader files.
