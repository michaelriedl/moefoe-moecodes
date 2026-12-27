# CLAUDE.md

## Project

This repository trains and deploys deep learning models. The models detect code cards in Pokemon
card opening videos on YouTube. The deployment target is the original NVIDIA Jetson Nano.

## Tools

- Use `uv` to manage the environment and the dependencies.
- Use `ruff` to lint and format the code.
- Use `ty` to check the types.
- Use `pytest` to run the tests.
- Use Hydra for configuration management.
- Use Pydantic models to validate each Hydra configuration.

## Commands

```bash
uv sync --extra cu132             # Install the environment with CUDA PyTorch.
uv sync --extra cpu               # Install the environment with CPU PyTorch.
uv run ruff check                 # Lint the code.
uv run ruff format                # Format the code.
uv run ty check                   # Check the types.
uv run pytest                     # Run the tests.
uv run python -m moecodes.data    # Run the data pipeline.
uv run python -m moecodes.train   # Train the detector.
uv run tensorboard --logdir outputs   # Show the training logs.
uv run python -m moecodes.channel # List the channel videos and mark the relevant ones.
uv run python -m moecodes.prelabel weights=<model.pt> video_id=<id>   # Export CVAT pre-labels.
uv run python scripts/add_cvat_video.py <export.zip> data/frames/<id> data/kaggle-dataset/frames
                                  # Add a checked CVAT task to the dataset folder.
uvx --with six kaggle datasets version -p data/kaggle-dataset -r zip -m <msg>
                                  # Upload a new dataset version.
uv run python -m moecodes.export weights=$PWD/<model.pt> hydra.run.dir=outputs/export
                                  # Export the detector to ONNX for the Nano.
uv run python scripts/evaluate_sightings.py <detections.csv> data/kaggle-dataset/frames data/videos <val_fraction>
                                  # Compare the detector sightings with the labels.
uv run yt-dlp -f "bv*[height<=720][vcodec^=avc1]" -S res,fps --no-playlist -o "data/videos720/%(id)s.%(ext)s" <url>
                                  # Download a 720p video for the code reader.
uv run python scripts/detect_onnx.py <video> data/codes <export_dir>
                                  # Run the detector on a video. Run from the repository root.
uv run python scripts/propose_codes.py data/codes/<id>     # Propose the codes after the read stage.
uv run python scripts/review_codes.py data/codes/<id>      # Check the proposed codes in a web app.
uv run --script scripts/export_paddleocr.py <export_dir> 320 48 320
                                  # Export the PP-OCRv5 code reader to ONNX for the Nano.
uv run python scripts/read_onnx.py <video_out_dir> <export_dir>
                                  # Read the codes of one detector output folder. Run from the repository root.
uv run python scripts/evaluate_codes.py <video_out_dir> data/codes/<id>
                                  # Compare the read codes with the checked codes.
PYTHONPATH=lib python3 -m moecodes_device <url> --out-dir output   # Run on the Nano, in ~/moecodes.
PYTHONPATH=lib python3 -m moecodes_device.detect <video> --out-dir output   # Run only the detector stage on the Nano.
PYTHONPATH=lib python3 -m moecodes_device.read output/<id>         # Run only the read stage on the Nano.
```

See `README.md` for the order of the steps.

Do not add `--extra cpu` to `uv run` on a computer with the `cu132` extra. It replaces the CUDA PyTorch
with the CPU PyTorch.

The `cpu` and `cu132` extras select the PyTorch build. Install one of them.
CI uses the `cpu` extra.

## Configuration

- Put the Hydra YAML files in `src/moecodes/configs/`.
- Validate each configuration with a Pydantic model in `src/moecodes/config.py`.
- Forbid extra fields in each Pydantic model.
- Override values on the command line, for example `frame_stride=5`.

## Deployment constraints

The original Jetson Nano stops at JetPack 4.6. This gives Python 3.6 and TensorRT 8.2 on the device.

- Train the models on a workstation, not on the Jetson Nano.
- Export the models to ONNX on the workstation.
- Build the TensorRT engine on the Jetson Nano.
- Keep the code that runs on the device compatible with Python 3.6.
- Do not import training code or configuration code in the code that runs on the device.

## Write prose in Simplified Technical English

Write all English prose (replies, documentation, code comments, commit messages and PR text) in
ASD-STE100 Simplified Technical English. Code, commands, identifiers and quoted text stay as they are.

- Keep procedural sentences to 20 words or fewer, and descriptive sentences to 25 words or fewer.
- Use the active voice.
- Write instructions in the imperative, one instruction per sentence.
- Use one word for one meaning, and keep that meaning everywhere.
- Prefer simple, common words. Define a technical term the first time you use it.
- Keep paragraphs to six sentences or fewer.

## Keep everything minimal

### Implementations

- Write the minimum code that solves the current task.
- Do not add features, options or abstractions that the task does not need.
- Do not add code for possible future use.
- Prefer a function to a class when the code keeps no state.
- Change only the code that the task needs.

### Tests

- Write the minimum tests that show the code works.
- Test behavior, not implementation details.
- Write one test for each behavior. Do not repeat a test with small changes.
- Do not test third-party libraries.
- Do not write tests for trivial code, such as simple data containers.

### Docstrings

- Write docstrings in the Google format.
- Keep each docstring short. Tell what the code does, not how it does it.
- Include the `Args`, `Returns` and `Raises` sections only when they add information.
- Do not repeat type hints in the docstring text.

Example:

```python
def load_frames(video_path: Path, stride: int) -> list[np.ndarray]:
    """Load every n-th frame from a video.

    Args:
        video_path: Path to the video file.
        stride: Number of frames between two loaded frames.

    Returns:
        The loaded frames in RGB order.

    Raises:
        FileNotFoundError: If the video file does not exist.
    """
```

## Git

- The `main` branch is protected. Do not push to `main`.
- Make all changes on a branch and open a pull request.
