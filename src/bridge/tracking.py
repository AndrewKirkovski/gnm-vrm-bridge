"""One face per frame. Use Google GLR for framing and GMR for expression and pose."""

import json
import os
import shutil
import tempfile
from time import perf_counter

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from .models import ROOT

NAMES = json.loads((ROOT / "channels.json").read_text("utf-8"))


def crop(image, box, size, padding):
    x, y, width = box
    scale = size / width
    transform = np.array([[scale, 0, size / 2 - x * scale], [0, scale, size / 2 - y * scale]])
    return cv2.warpAffine(image, transform, (size, size), borderMode=padding)[None]


class FaceBox:
    def __init__(self, folder, backend):
        if backend == "DirectML":
            self.run = directml(folder, "glr", ["t890", "t892"])
        else:
            self.model = Interpreter(model_path=str(folder / "glr.tflite"), num_threads=6)
            self.signature = self.model.get_signature_runner()
            self.run = self.litert
        self.box = None
        self.skip = 0
        self.search = 0

    def litert(self, image):
        result = self.signature(image=image)
        return result["landmarks_pixel"], result["landmarks_variances"]

    def locate(self, image, *, fresh=False):
        if not fresh and self.skip and self.box:
            self.skip -= 1
            return self.box
        h, w = image.shape[:2]
        # A distant face can be too small for a full-frame GLR crop.
        windows = (
            (w / 2, h / 2, max(w, h)),
            (w / 2, h * 0.45, h * 0.65),
            (w * 0.28, h * 0.45, h * 0.65),
            (w * 0.72, h * 0.45, h * 0.65),
        )
        box = self.box or windows[self.search]
        for _ in range(1 if self.box else 2):
            landmarks, variances = self.run(crop(image, box, 448, cv2.BORDER_CONSTANT))
            points = landmarks[0]
            sigma = np.sqrt(np.maximum(variances, 0)).mean()
            x, y, size = box
            low, high = points.min(0), points.max(0)
            center = (low + high) * 0.5
            cx, cy = (center - 224) * (size / 448) + [x, y]
            width = (high - low).max() * 1.2 * size / 448
            if not (sigma < 16 and 0 < cx < w and 0 < cy < h and 40 < width < 2 * max(w, h)):
                self.box = None
                self.search = (self.search + 1) % len(windows)
                return None
            box = (cx, cy, width)
        self.search = 0
        self.box = box
        self.skip = 2
        return box


def directml(folder, name, outputs):
    import onnxruntime as ort

    # ORT locates the external tensors next to the graph, never in the app folder.
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".onnx", delete=False) as file:
        path = file.name
    try:
        shutil.copyfile(ROOT / (name + ".onnx"), path)
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        session = ort.InferenceSession(path, options, providers=["DmlExecutionProvider"])
        if "DmlExecutionProvider" not in session.get_providers():
            raise RuntimeError("DirectML is unavailable. Select CPU.")
    finally:
        os.unlink(path)

    def predict(x):
        return session.run(outputs, {"t0": x})

    return predict


class Tracker:
    def __init__(self, folder, backend="DirectML"):
        self.face = FaceBox(folder, backend)
        self.mapper = Interpreter(model_path=str(folder / "mapper.tflite"), num_threads=2)
        self.mapper.allocate_tensors()
        self.src = self.mapper.get_input_details()[0]["index"]
        self.dest = self.mapper.get_output_details()[0]["index"]
        if backend == "DirectML":
            self.predict = directml(folder, "gmr", ["t2604", "t2658"])
        else:
            self.cpu = Interpreter(model_path=str(folder / "gmr.tflite"), num_threads=8)
            self.signature = self.cpu.get_signature_runner("inference")
            self.predict = self.litert

    def litert(self, image):
        result = self.signature(color_image=image)
        return result["expression.coefficients"], result["rotations.rotmats"]

    def infer(self, image):
        expression, rot = self.predict(image)
        self.mapper.set_tensor(self.src, expression)
        self.mapper.invoke()
        weights = self.mapper.get_tensor(self.dest)[0]
        if not (np.isfinite(rot).all() and np.isfinite(weights).all()):
            raise ValueError("Invalid tracking output. Try CPU mode.")
        return dict(zip(NAMES, weights.tolist(), strict=True)), rot[0]

    def track(self, frame, *, fresh=False):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box = self.face.locate(rgb, fresh=fresh)
        if box is None:
            return None
        return self.infer(crop(rgb, box, 252, cv2.BORDER_REPLICATE))


def benchmark(tracker, image=None, count=30, *, stop=None):
    """Include GLR framing only when a real input was supplied."""
    x = np.zeros((1, 252, 252, 3), np.uint8)
    timings = []
    if stop is not None and stop.is_set():
        raise InterruptedError("Stopped")
    for i in range(count + 5):
        start = perf_counter()
        result = tracker.infer(x) if image is None else tracker.track(image)
        elapsed = perf_counter() - start
        if stop is not None and stop.is_set():
            raise InterruptedError("Stopped")
        if result is None:
            raise ValueError("No face in the benchmark input")
        if i >= 5:
            timings.append(1000 * elapsed)
    return dict(
        frames=count,
        scope="GMR + mapper" if image is None else "GLR + GMR + mapper",
        fps=round(1000 / np.mean(timings), 2),
        median_ms=round(float(np.median(timings)), 2),
        p95_ms=round(float(np.percentile(timings, 95)), 2),
    )
