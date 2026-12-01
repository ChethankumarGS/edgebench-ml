"""Runtime adapters. Each exposes load(), run(tensor)->numpy array and name."""
from pathlib import Path

import numpy as np
import torch


class TorchRuntime:
    name = "pytorch-fp32"

    def __init__(self, model):
        self.model = model.eval()

    def run(self, x):
        with torch.no_grad():
            return self.model(x).numpy()


class OnnxRuntimeAdapter:
    def __init__(self, path: Path, name: str):
        import onnxruntime as ort
        self.name = name
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def run(self, x):
        return self.sess.run(None, {self.input_name: x.numpy()})[0]


class TFLiteAdapter:
    """Runs an already converted .tflite file.

    PyTorch -> TFLite conversion is NOT done by this repo. This adapter only
    loads a .tflite file you supply, and needs tflite_runtime or tensorflow.
    It is not exercised by the tests or CI.
    """
    name = "tflite"

    def __init__(self, path: Path):
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
        self.it = Interpreter(model_path=str(path))
        self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]
        self.o = self.it.get_output_details()[0]

    def run(self, x):
        self.it.set_tensor(self.i["index"], x.numpy().astype(np.float32))
        self.it.invoke()
        return self.it.get_tensor(self.o["index"])
