import hashlib
import io
import json
import socket
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

import numpy as np
from pythonosc.osc_packet import OscPacket

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bridge import live, models, motion, tracking  # noqa: E402


def sample(**values):
    return {**dict.fromkeys(tracking.NAMES, 0.0), **values}, np.repeat(np.eye(3)[None], 4, axis=0)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.target = self.path / "fake.tflite"
        self.spec = dict(size=4, sha256=hashlib.sha256(b"good").hexdigest())
        self.face = motion.Motion("ARKit", live.settings({"smoothing": 0, "strength": 1}))

    def test_channels(self):
        self.assertEqual(len(set(tracking.NAMES)), 68)
        self.assertEqual(len(self.face.values), 52)
        self.assertEqual(len(motion.load_profile("Basic")), 6)

    def test_center_and_blink(self):
        a = sample(eyes_closed_l=0.2)
        self.face.update(a)
        weights, q = self.face.update(sample(eyes_closed_l=0.6, jaw_drop=0.75))
        self.assertAlmostEqual(weights["EyeBlinkLeft"], 0.5)
        self.assertEqual(weights["EyeBlinkRight"], 0)
        self.assertEqual(weights["JawOpen"], 0.75)
        self.assertEqual(q, (0, 0, 0, 1))
        self.face.reset()
        weights, _ = self.face.update(sample(jaw_drop=0.4))
        self.assertEqual(weights["JawOpen"], 0)

    def test_neutral_is_exact_after_calibration(self):
        data, rot = sample(jaw_drop=0.17)
        rot = rot.astype(np.float32)
        rot[2, 0, 2] = 1e-8
        weights, q = self.face.update((data, rot))
        self.assertEqual(max(weights.values()), 0)
        self.assertEqual(q, (0, 0, 0, 1))

    def test_head_and_gaze(self):
        self.face.update(sample())
        data, rot = sample()
        rot[1] = rot[2] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        weights, q = self.face.update((data, rot))
        self.assertEqual(weights["EyeLookOutLeft"], 1)
        self.assertAlmostEqual(np.linalg.norm(q), 1)
        self.assertGreater(q[1], 0)

    def test_loss_and_ears(self):
        face = motion.Motion("ARKit", live.settings(dict(ears=True, smoothing=0.5)))
        face.update(sample())
        face.update(sample(brow_lowerer_r=1))
        self.assertAlmostEqual(face.update(None)[0]["Ears Back"], 0.25)
        for _ in range(10):
            face.update(None)
        self.assertLess(max(face.values.values()), 0.001)

    def test_invalid_profile(self):
        file = self.path / "bad.json"
        file.write_text('{"Blink":["unknown"]}', encoding="utf-8")
        with self.assertRaises(ValueError):
            motion.load_profile(str(file))

    def test_settings(self):
        for bad in (
            dict(port=0),
            dict(camera=-1),
            dict(smoothing=1),
            dict(strength="nan"),
            dict(backend="xyz"),
        ):
            with self.assertRaises(ValueError):
                live.settings(bad)
        with patch.object(live, "HOME", self.path):
            (self.path / "settings.json").write_text("?", encoding="utf-8")
            self.assertEqual(live.read_settings(), live.DEFAULTS)

    def test_udp(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.settimeout(2)
            receiver.bind(("127.0.0.1", 0))
            sender = motion.Sender(receiver.getsockname()[1])
            self.face.update(sample())
            sender.send(self.face, sample(jaw_drop=0.5))
            sender.close(self.face)
            for value in (0.5, 0):
                messages = [p.message for p in OscPacket(receiver.recv(65535)).messages]
                self.assertEqual(messages[0].address, "/VMC/Ext/OK")
                self.assertEqual(messages[2].params[0], "Head")
                self.assertEqual(messages[-1].address, "/VMC/Ext/Blend/Apply")
                self.assertEqual(dict(m.params for m in messages[3:-1])["JawOpen"], value)

    def test_corrupt_and_short(self):
        self.target.write_bytes(b"good")
        for content in (b"no", b"evil", b"extra"):
            with self.assertRaises(ValueError):
                models.install(io.BytesIO(content), self.target, self.spec, lambda _: None)
            self.assertEqual(self.target.read_bytes(), b"good")
            self.assertEqual(list(self.path.iterdir()), [self.target])

    def test_interrupted_and_retry(self):
        with self.assertRaises(InterruptedError):
            models.install(
                io.BytesIO(b"good"), self.target, self.spec, Mock(side_effect=InterruptedError)
            )
        self.assertFalse(self.target.exists())
        with (
            patch.object(models, "FILES", {"fake": dict(self.spec, url="https://example.invalid")}),
            patch("urllib.request.urlopen", return_value=io.BytesIO(b"good")) as url,
        ):
            models.ensure(self.path, lambda _: None, download=True)
            models.ensure(self.path, lambda _: None, download=True)
            url.assert_called_once()

    def test_offline(self):
        archive = self.path / "models.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("fake.tflite", b"good")
            z.writestr("unrelated", b"ignore")
        with patch.object(models, "FILES", {"fake": self.spec}):
            models.ensure(self.path, lambda _: None, archive=archive)
        self.assertTrue(models.valid(self.target, self.spec))
        self.assertFalse((self.path / "unrelated").exists())

    def test_disconnect(self):
        camera = Mock()
        camera.read.return_value = (False, None)
        q = Queue()
        with patch("cv2.VideoCapture", return_value=camera):
            live.capture(0, q, threading.Event())
        self.assertIsInstance(q.get_nowait(), RuntimeError)
        camera.release.assert_called_once()

    def test_missing_face(self):
        detector = tracking.FaceBox.__new__(tracking.FaceBox)
        detector.skip = detector.search = 0
        detector.box = None
        detector.run = lambda image: (np.zeros((1, 729, 2)), np.full((1, 729, 1), 10000.0))
        for _ in range(5):
            self.assertIsNone(detector.locate(np.zeros((480, 640, 3), np.uint8)))

    def test_graph_manifest(self):
        import onnx

        for model in ["glr", "gmr"]:
            graph = onnx.load(str(models.ROOT / (model + ".onnx")), load_external_data=False)
            for value in graph.graph.initializer:
                if value.external_data:
                    meta = {x.key: x.value for x in value.external_data}
                    self.assertEqual(meta["location"], model + ".tflite")
                    self.assertLessEqual(
                        int(meta["offset"]) + int(meta["length"]), models.FILES[model]["size"]
                    )
            self.assertEqual(len(graph.graph.output), 2)
        self.assertEqual(len(json.loads((models.ROOT / "models.json").read_text())), 3)
