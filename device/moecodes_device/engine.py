"""TensorRT 8.2 engine of a model on the Jetson Nano."""

from pathlib import Path
from typing import List

import numpy as np
import pycuda.autoinit  # noqa: F401 (It makes the CUDA context.)
import pycuda.driver as cuda
import tensorrt as trt


class TrtEngine:
    """Run an engine on one input at a time."""

    def __init__(
        self, engine_path: Path, input_name: str, output_names: List[str]
    ) -> None:
        """Load the engine and allocate the input and output buffers one time.

        Args:
            engine_path: Path of the engine that `trtexec` built.
            input_name: Name of the input binding in the ONNX export.
            output_names: Names of the output bindings in the ONNX export.

        Raises:
            ValueError: If the engine does not have the binding names.
        """
        self.input_name = input_name
        self.output_names = output_names
        # The runtime must live longer than the engine, so the object keeps both.
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(str(engine_path), "rb") as file:
            self.engine = self.runtime.deserialize_cuda_engine(file.read())
        self.context = self.engine.create_execution_context()
        self.buffers = {}  # Host and device buffer for each binding name.
        bindings = [0] * self.engine.num_bindings
        for name in [input_name] + output_names:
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

    def __call__(self, image: np.ndarray) -> List[np.ndarray]:
        """Return the outputs of one input without the batch dimension.

        Args:
            image: Model input with the batch dimension of size 1.
        """
        host, device = self.buffers[self.input_name]
        np.copyto(host, image)
        cuda.memcpy_htod(device, host)
        self.context.execute_v2(self.bindings)
        outputs = []
        for name in self.output_names:
            host, device = self.buffers[name]
            cuda.memcpy_dtoh(host, device)
            outputs.append(host[0].copy())
        return outputs
