"""Latest-frame webcam capture, monitoring and local VMC output."""

import json
import threading
import time
from pathlib import Path
from queue import Empty, Full, Queue

import cv2

from .models import HOME
from .motion import Motion, Sender
from .tracking import Tracker

DEFAULTS = dict(
    camera=0,
    port=39539,
    backend="DirectML",
    profile="ARKit",
    strength=1.4,
    sensitivity=1.0,
    smoothing=0.35,
    ears=False,
)


def settings(values):
    result = {**DEFAULTS, **values}
    for key, lo, hi in (
        ("camera", 0, 32),
        ("port", 1, 65535),
        ("strength", 0, 3),
        ("sensitivity", 0, 2),
        ("smoothing", 0, 0.95),
    ):
        v = float(result[key])
        if not lo <= v <= hi or (key in ("camera", "port") and not v.is_integer()):
            raise ValueError(f"{key.title()} must be between {lo} and {hi}.")
        result[key] = int(v) if key in ("camera", "port") else v
    if result["backend"] not in ("DirectML", "CPU") or type(result["ears"]) is not bool:
        raise ValueError("Invalid tracking settings")
    if result["profile"] not in ("ARKit", "Basic"):
        if not isinstance(result["profile"], str) or not Path(result["profile"]).is_file():
            raise ValueError("Select a mapping profile")
    return {k: result[k] for k in DEFAULTS}


def read_settings():
    try:
        return settings(json.loads((HOME / "settings.json").read_text("utf-8")))
    except (ValueError, OSError, TypeError):
        return DEFAULTS.copy()


def capture(index, frames, stop):
    camera = None
    try:
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = None
            if stop.is_set():
                return
            camera = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if not camera.isOpened():
            raise RuntimeError("Cannot open camera. Check its index and close other camera apps.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        while not stop.is_set():
            ok, image = camera.read()
            if stop.is_set():
                break
            if not ok or image is None:
                raise RuntimeError("Camera disconnected. Reconnect and start again.")
            try:
                frames.put_nowait((time.perf_counter(), image))
            except Full:
                try:
                    frames.get_nowait()
                except Empty:
                    pass
                frames.put_nowait((time.perf_counter(), image))
    except Exception as error:
        while not stop.is_set():
            try:
                frames.put(error, timeout=0.1)
                break
            except Full:
                pass
    finally:
        if camera is not None:
            camera.release()


def live(folder, cfg, stop, calibrate, report, seconds=0, *, on_slow_stop=None):
    motion = Motion(cfg["profile"], cfg)
    report("Loading " + cfg["backend"])
    tracker = Tracker(folder, cfg["backend"])
    if stop.is_set():
        return
    frames = Queue(maxsize=1)
    sender = Sender(cfg["port"])
    thread = threading.Thread(target=capture, args=(cfg["camera"], frames, stop), daemon=True)
    thread.start()
    report("Opening camera")
    start = last = recent = time.perf_counter()
    total = hits = packets = 0
    now = start
    elapsed = 0
    try:
        while not stop.is_set():
            try:
                item = frames.get(timeout=0.25)
            except Empty:
                sender.send(motion, None)
                if time.perf_counter() - recent > 8:
                    raise RuntimeError("No camera frames for 8 seconds.")
                continue
            if isinstance(item, Exception):
                raise item
            if stop.is_set():
                break
            timestamp, image = item
            recent = time.perf_counter()
            # A click during inference must apply to a later detection.
            recalibrating = calibrate.is_set()
            result = tracker.track(image, fresh=recalibrating)
            if recalibrating and result is not None:
                motion.reset()
                calibrate.clear()
            sender.send(motion, result)
            now = time.perf_counter()
            if total == 0:
                start = last = recent
            total += 1
            hits += int(result is not None)
            packets += 1
            elapsed += now - timestamp
            if now - last >= 0.5:
                report(
                    dict(
                        fps=round(packets / (now - last), 1),
                        latency=round(elapsed * 1000 / packets, 1),
                        tracked=result is not None,
                        frames=total,
                        hits=hits,
                    )
                )
                packets = elapsed = 0
                last = now
            if seconds and now - start >= seconds:
                break
    finally:
        stop.set()
        try:
            sender.close(motion)
        finally:
            thread.join(timeout=2)
            if thread.is_alive():
                if on_slow_stop is None:
                    raise RuntimeError("Camera did not close within two seconds.")
                on_slow_stop()
                thread.join()
    return dict(
        frames=total, tracked=hits, fps=round(max(0, total - 1) / max(0.001, now - start), 1)
    )
