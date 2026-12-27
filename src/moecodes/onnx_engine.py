"""Run the exported models with onnxruntime as the Nano runs them with TensorRT."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime as ort

# The device configuration. The scripts that use it run from the repository root.
DEVICE_CONFIG = Path("device/config.json")
# Threads of each onnxruntime session. More threads make parallel runs slower.
ONNX_THREADS = 4


def onnx_engine(path: Path) -> Callable[[np.ndarray], list[np.ndarray]]:
    """Make an engine of an ONNX file with the convention of `TrtEngine`.

    The engine takes one input and gives all outputs without the batch dimension.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = ONNX_THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name

    def engine(x: np.ndarray) -> list[np.ndarray]:
        return [np.asarray(y)[0] for y in session.run(None, {input_name: x})]

    return engine
