"""TensorRT 8.2 engine of the detector on the Jetson Nano."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pycuda.autoinit  # noqa: F401 (It makes the CUDA context.)
import pycuda.driver as cuda
import tensorrt as trt

INPUT_NAME = "image"
OUTPUT_NAMES = ["cls_logits", "bbox_regression"]  # The names of the ONNX export.


class TrtEngine:
    """Run the detector engine on one image at a time."""

    def __init__(self, engine_path: Path) -> None:
        """Load the engine and allocate the input and output buffers one time.

        Args:
            engine_path: Path of the engine that `trtexec` built.

        Raises:
            ValueError: If the engine does not have the binding names of the export.
        """
        # The runtime must live longer than the engine, so the object keeps both.
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(str(engine_path), "rb") as file:
            self.engine = self.runtime.deserialize_cuda_engine(file.read())
        self.context = self.engine.create_execution_context()
        self.buffers = {}  # Host and device buffer for each binding name.
        bindings = [0] * self.engine.num_bindings
        for name in [INPUT_NAME] + OUTPUT_NAMES:
            index = self.engine.get_binding_index(name)
            if index < 0:
                raise ValueError(f"The engine has no binding with the name {name}.")
            shape = tuple(self.engine.get_binding_shape(index))
            dtype = trt.nptype(self.engine.get_binding_dtype(index))
            host = cuda.pagelocked_empty(shape, dtype)
            device = cuda.mem_alloc(host.nbytes)
            self.buffers[name] = (host, device)
            bindings[index] = int(device)
        self.bindings = bindings

    def __call__(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return the class logits and the box offsets of one image.

        Args:
            image: Model input with the shape `(1, 3, height, width)`.

        Returns:
            The class logits `(anchors, 2)` and the box offsets `(anchors, 4)`.
        """
        host, device = self.buffers[INPUT_NAME]
        np.copyto(host, image)
        cuda.memcpy_htod(device, host)
        self.context.execute_v2(self.bindings)
        outputs = []
        for name in OUTPUT_NAMES:
            host, device = self.buffers[name]
            cuda.memcpy_dtoh(host, device)
            outputs.append(host[0].copy())
        return outputs[0], outputs[1]
