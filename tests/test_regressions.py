import json
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from queue import SimpleQueue
from unittest.mock import Mock, call, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from bridge import live, tracking, ui  # noqa: E402
from scripts import build  # noqa: E402


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        # Exercise the actual worker and event handlers without starting Tk.
        self.app = Mock(
            busy=False,
            folder=self.folder,
            controls=[],
            events=SimpleQueue(),
            stop=threading.Event(),
            waiting_for_camera=threading.Event(),
            calibrate=threading.Event(),
            values={"backend": Mock()},
        )
        self.app.values["backend"].get.return_value = "DirectML"

    def test_slow_camera_keeps_worker_busy_until_release(self):
        entered = threading.Event()
        resume = threading.Event()
        camera = Mock()

        def delayed_read():
            entered.set()
            resume.wait(10)
            return True, object()

        camera.read.side_effect = delayed_read
        app = self.app
        app.busy = True
        with (
            patch.object(ui, "ensure"),
            patch.object(live, "Tracker"),
            patch.object(live, "Sender"),
            patch("cv2.VideoCapture", return_value=camera),
        ):
            worker = threading.Thread(
                target=ui.App.worker, args=(app, "live", live.DEFAULTS, None), daemon=True
            )
            worker.start()
            try:
                self.assertTrue(entered.wait(3))
                ui.App.start(app, "live")  # Press Stop while read() is blocked.
                self.assertTrue(app.waiting_for_camera.wait(5))
                ui.App.poll(app)
                self.assertTrue(app.busy)
                self.assertTrue(worker.is_alive())
                camera.release.assert_not_called()
                ui.App.quit_app(app)
                app.destroy.assert_called_once()
            finally:
                resume.set()
                worker.join(3)
            self.assertFalse(worker.is_alive())
            camera.read.assert_called_once()
            camera.release.assert_called_once()
            ui.App.poll(app)
            self.assertFalse(app.busy)
            app.status.set.assert_any_call("Camera stopped")

    def test_next_action_cannot_revive_old_camera_or_metrics(self):
        app = self.app
        old_stop = app.stop
        old_stop.set()
        app.latest = {"fps": 20}
        with patch.object(ui, "HOME", self.folder), patch("threading.Thread"):
            ui.App.start(app, "demo")
        self.assertTrue(old_stop.is_set())
        self.assertFalse(app.stop.is_set())
        self.assertEqual(app.latest, {})

    def test_fresh_detection_rejects_background_despite_cached_box(self):
        tracker = tracking.Tracker.__new__(tracking.Tracker)
        with patch.object(tracking, "directml"):
            tracker.face = tracking.FaceBox(self.folder, "DirectML")
        tracker.face.run.return_value = (np.zeros((1, 2, 2)), np.full((1, 2, 1), 10000))
        tracker.face.box = (320, 240, 180)
        tracker.face.skip = 2
        tracker.infer = Mock()
        black = np.zeros((480, 640, 3), np.uint8)
        self.assertIsNotNone(tracker.track(black))
        tracker.face.run.assert_not_called()
        self.assertIsNone(tracker.track(black, fresh=True))
        tracker.face.run.assert_called_once()
        tracker.infer.assert_called_once()
        self.assertIsNone(tracker.face.box)

    def test_calibration_waits_for_new_valid_frame_after_click(self):
        stop, request = threading.Event(), threading.Event()
        frames = SimpleQueue()
        for i in range(3):
            frames.put((0, i))
        motion = Mock()

        def track(frame, *, fresh):
            if frame == 0:
                request.set()  # Click during a prediction already in progress.
                return "old"
            self.assertTrue(request.is_set())
            motion.reset.assert_not_called()
            if frame == 1:
                return None
            stop.set()
            return "new"

        tracker = Mock()
        tracker.track.side_effect = track
        with (
            patch.object(live, "Motion", return_value=motion),
            patch.object(live, "Tracker", return_value=tracker),
            patch.object(live, "Sender") as sender,
            patch.object(live, "Queue", return_value=frames),
            patch.object(live, "capture"),
        ):
            live.live(self.folder, live.DEFAULTS, stop, request, Mock())
        self.assertEqual(
            tracker.track.call_args_list,
            [call(0, fresh=False), call(1, fresh=True), call(2, fresh=True)],
        )
        motion.reset.assert_called_once()
        sender.return_value.send.assert_called_with(motion, "new")
        self.assertFalse(request.is_set())

    def test_cancel_benchmark_during_warmup_and_final_prediction(self):
        for cancel_at in (1, 12, 35):
            with self.subTest(cancel_at=cancel_at):
                app = self.app
                app.stop.clear()
                tracker = Mock()

                def predict(image):
                    if tracker.infer.call_count == cancel_at:
                        app.stop.set()
                    return object()

                tracker.infer.side_effect = predict
                with patch.object(ui, "ensure"), patch.object(ui, "Tracker", return_value=tracker):
                    ui.App.worker(app, "benchmark", live.DEFAULTS, None)
                self.assertEqual(tracker.infer.call_count, cancel_at)
                self.assertIn("Running", app.events.get_nowait())
                self.assertEqual(app.events.get_nowait(), "Stopped")
                self.assertIsNone(app.events.get_nowait())

    def test_diagnostics_keep_measured_backend_after_switch(self):
        app = self.app
        path = self.folder / "result.json"
        with (
            patch.object(ui, "ensure"),
            patch.object(ui, "Tracker"),
            patch.object(ui, "benchmark", return_value={"fps": 10, "p95_ms": 105}),
        ):
            ui.App.worker(app, "benchmark", live.DEFAULTS, None)
        ui.App.poll(app)
        app.values["backend"].get.return_value = "CPU"
        with patch.object(ui.filedialog, "asksaveasfilename", return_value=str(path)):
            ui.App.diagnostics(app)
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["backend"], "DirectML")
        self.assertEqual(report["latest"]["fps"], 10)

    def test_portable_readme_build_guide(self):
        app = self.folder / build.NAME
        app.mkdir()
        with (
            patch.object(build, "APP", app),
            patch.object(build, "DIST", self.folder),
            patch.object(build, "licenses"),
        ):
            build.package()
        with zipfile.ZipFile(self.folder / (build.NAME + "-win-x64.zip")) as archive:
            self.assertIn(b"(CONTRIBUTING.md)", archive.read(build.NAME + "/README.md"))
            self.assertEqual(
                archive.read(build.NAME + "/CONTRIBUTING.md"),
                (ROOT / "CONTRIBUTING.md").read_bytes(),
            )
