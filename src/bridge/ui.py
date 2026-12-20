"""Desktop controls. The capture thread never sends pixels to the UI."""

import json
import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np

from . import VERSION
from .live import live, read_settings, settings
from .models import FILES, HOME, ensure
from .motion import Motion, Sender
from .tracking import NAMES, Tracker, benchmark

BG = "#10161e"
PANEL = "#1b2532"
TEXT = "#f2f6fa"
MUTED = "#afc0d3"
ACCENT = "#74e2c0"


def demo(cfg, stop, report):
    motion = Motion(cfg["profile"], cfg)
    sender = Sender(cfg["port"])
    start = time.monotonic()
    try:
        while not stop.wait(1 / 30):
            t = time.monotonic() - start
            raw = dict.fromkeys(NAMES, 0.0)
            rot = np.repeat(np.eye(3)[None], 4, axis=0)
            if t > 0.25:
                angle = 0.38 * math.sin(1.9 * t)
                c, s = math.cos(angle), math.sin(angle)
                rot[0] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
                raw["jaw_drop"] = 0.5 * abs(math.sin(4 * t))
                raw["eyes_closed_l"] = raw["eyes_closed_r"] = float(t % 2 < 0.18)
                raw["lip_corner_puller_l"] = raw["lip_corner_puller_r"] = 0.35
            sender.send(motion, (raw, rot))
            if t >= 10:
                break
        report("Test complete. Check for head turns, blinks and jaw movement.")
    finally:
        sender.close(motion)


class App(tk.Tk):
    def __init__(self, folder):
        super().__init__()
        self.title("GNM VRM Bridge")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.folder = folder
        self.events = queue.SimpleQueue()
        self.stop = threading.Event()
        self.waiting_for_camera = threading.Event()
        self.calibrate = threading.Event()
        self.busy = False
        self.controls = []
        self.latest = {}
        self.values = {
            key: (tk.BooleanVar(value=v) if isinstance(v, bool) else tk.StringVar(value=v))
            for key, v in read_settings().items()
        }
        self.status = tk.StringVar(value="Select Download models or import an offline ZIP.")
        self.numbers = tk.StringVar(value="FPS   --      Processing   --      Frames   --")
        self.model_state = tk.StringVar()
        self.models()
        self.protocol("WM_DELETE_WINDOW", self.quit_app)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground="#fff", foreground=BG, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", "#fff")])
        wrap = tk.Frame(self, bg=BG, padx=24, pady=20)
        wrap.pack()
        self.label(wrap, "GNM VRM Bridge", 21, TEXT, True).pack(anchor="w")
        self.label(wrap, "Local webcam tracking     /     " + VERSION, 10, MUTED).pack(anchor="w")
        top = self.panel(wrap)
        self.label(top, "Google GNM v4", 12, TEXT, True).pack(anchor="w")
        self.label(top, self.model_state, 10, MUTED).pack(anchor="w", pady=(0, 8))
        self.button(top, "Download models", lambda: self.start("download")).pack(side="left")
        self.button(top, "Import ZIP", self.offline).pack(side="left", padx=6)
        self.button(top, "Benchmark", lambda: self.start("benchmark")).pack(side="left")
        opts = self.panel(wrap)
        for i, (label, key, choices) in enumerate(
            (
                ("Camera index", "camera", None),
                ("VMC port", "port", None),
                ("Inference", "backend", ["DirectML", "CPU"]),
                ("Face profile", "profile", ["ARKit", "Basic"]),
                ("Head sensitivity", "sensitivity", None),
                ("Expression gain", "strength", None),
                ("Smoothing", "smoothing", None),
            )
        ):
            row, col = divmod(i, 2)
            cell = tk.Frame(opts, bg=PANEL)
            cell.grid(row=row, column=col, padx=(0 if col == 0 else 14, 0), pady=4, sticky="ew")
            self.label(cell, label, 10, MUTED).pack(anchor="w")
            if choices:
                control = ttk.Combobox(
                    cell,
                    textvariable=self.values[key],
                    values=choices,
                    state="readonly",
                    width=24,
                    font=("Segoe UI", 10),
                )
            else:
                control = tk.Entry(
                    cell,
                    textvariable=self.values[key],
                    width=27,
                    bg="#fff",
                    fg=BG,
                    relief="flat",
                    font=("Segoe UI", 11),
                )
            control.pack(fill="x", ipady=3 if not choices else 0)
            self.controls.append(control)
        ear = tk.Checkbutton(
            opts,
            text="Custom ear clips",
            variable=self.values["ears"],
            bg=PANEL,
            fg=TEXT,
            selectcolor=BG,
            activebackground=PANEL,
            activeforeground=TEXT,
            font=("Segoe UI", 10),
        )
        ear.grid(row=3, column=1, sticky="sw", padx=12)
        self.controls.append(ear)
        self.button(opts, "Load custom profile", self.profile).grid(
            row=4, column=0, sticky="ew", pady=(8, 0)
        )
        self.button(opts, "Test motion (10 s)", lambda: self.start("demo")).grid(
            row=4, column=1, sticky="ew", pady=(8, 0), padx=(14, 0)
        )
        action = tk.Frame(wrap, bg=BG)
        action.pack(fill="x", pady=(16, 8))
        self.toggle = self.button(action, "Start tracking", lambda: self.start("live"), False)
        self.toggle.configure(bg=ACCENT, fg=BG)
        self.toggle.pack(side="left", expand=True, fill="x")
        self.center = self.button(action, "Calibrate", self.calibrate.set, False)
        self.center.configure(state="disabled")
        self.center.pack(side="left", padx=6)
        self.button(action, "Diagnostics", self.diagnostics, False).pack(side="left")
        self.label(wrap, self.numbers, 10, MUTED).pack(anchor="w")
        self.label(wrap, self.status, 10, ACCENT, wraplength=460, height=3).pack(anchor="w")
        self.after(80, self.poll)

    def label(self, parent, text, size, color, bold=False, **kw):
        arg = {"text": text} if isinstance(text, str) else {"textvariable": text}
        return tk.Label(
            parent,
            bg=parent["bg"],
            anchor="w",
            justify="left",
            fg=color,
            font=("Segoe UI", size, "bold" if bold else "normal"),
            **arg,
            **kw,
        )

    def panel(self, parent):
        box = tk.Frame(parent, bg=PANEL, padx=15, pady=11)
        box.pack(fill="x", pady=(12, 0))
        return box

    def button(self, parent, text, command, lock=True):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=6,
            cursor="hand2",
            bg="#344458",
            fg=TEXT,
            activebackground=ACCENT,
            activeforeground=BG,
            relief="flat",
            borderwidth=0,
        )
        if lock:
            self.controls.append(btn)
        return btn

    def models(self):
        count = sum((self.folder / (name + ".tflite")).is_file() for name in FILES)
        self.model_state.set(f"{count} of 3 files present    /    1.91 GB total")
        if count == 3:
            self.status.set("Ready. Face the camera with a neutral expression.")

    def offline(self):
        file = filedialog.askopenfilename(filetypes=[("Model archive", "*.zip")])
        if file:
            self.start("import", file)

    def profile(self):
        file = filedialog.askopenfilename(filetypes=[("Mapping profile", "*.json")])
        if file:
            self.values["profile"].set(file)

    def diagnostics(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".json", initialfile="gnm-diagnostics.json"
        )
        if path:
            summary = dict(
                version=VERSION,
                backend=self.latest.get("backend", self.values["backend"].get()),
                latest=self.latest,
                files={k: (self.folder / (k + ".tflite")).is_file() for k in FILES},
            )
            try:
                Path(path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
            except OSError as exc:
                self.status.set(str(exc))

    def start(self, mode, archive=None):
        if self.busy:
            self.stop.set()
            self.status.set("Stopping...")
            return
        try:
            cfg = settings({key: v.get() for key, v in self.values.items()})
            HOME.mkdir(parents=True, exist_ok=True)
            (HOME / "settings.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.busy = True
        self.stop = threading.Event()
        self.waiting_for_camera.clear()
        self.calibrate.clear()
        self.latest = {}
        for control in self.controls:
            control.configure(state="disabled")
        self.toggle.configure(
            text="Stop" if mode in ("demo", "live") else "Cancel",
            state="normal",
        )
        self.center.configure(state="normal" if mode == "live" else "disabled")
        self.status.set("Sending test motion to localhost" if mode == "demo" else "Checking models")
        self.numbers.set("Local UDP port " + str(cfg["port"]))
        threading.Thread(target=self.worker, args=(mode, cfg, archive), daemon=True).start()

    def worker(self, mode, cfg, archive):
        def post(item):
            if isinstance(item, dict):
                item = dict(item, backend=cfg["backend"])
            self.events.put(item)

        def slow_stop():
            self.waiting_for_camera.set()
            post("Waiting for camera release. You can close the app.")

        def progress(message):
            if self.stop.is_set():
                raise InterruptedError("Stopped")
            post(message)

        try:
            if mode == "demo":
                demo(cfg, self.stop, post)
                return
            ensure(self.folder, progress, download=mode == "download", archive=archive)
            if mode == "live":
                live(self.folder, cfg, self.stop, self.calibrate, post, on_slow_stop=slow_stop)
                post("Camera stopped")
            elif mode == "benchmark":
                progress("Running GMR and mapper on a synthetic input...")
                progress(benchmark(Tracker(self.folder, cfg["backend"]), stop=self.stop))
        except InterruptedError:
            post("Stopped")
        except Exception as exc:
            post("Error: " + str(exc).split("?")[0][:170])
        finally:
            post(None)

    def poll(self):
        while not self.events.empty():
            item = self.events.get()
            if item is None:
                self.busy = False
                for c in self.controls:
                    c.configure(state="readonly" if isinstance(c, ttk.Combobox) else "normal")
                self.center.configure(state="disabled")
                self.toggle.configure(text="Start tracking", state="normal")
                status = self.status.get()
                self.models()
                self.status.set(status)
            elif isinstance(item, str):
                self.status.set(item)
            else:
                self.latest = item
                if "tracked" in item:
                    self.numbers.set(
                        f"FPS   {item['fps']}      Processing   {item['latency']} ms      Frames   {item['frames']}"
                    )
                    self.status.set(
                        ("Tracking" if item["tracked"] else "Searching for face")
                        + "    /    Sending to 127.0.0.1:"
                        + self.values["port"].get()
                    )
                else:
                    self.status.set(
                        f"GMR + mapper    /    {item['fps']} FPS    /    p95 {item['p95_ms']} ms"
                    )
        self.after(80, self.poll)

    def quit_app(self):
        if self.busy and not self.waiting_for_camera.is_set():
            self.stop.set()
            self.status.set("Finishing current operation before closing...")
            self.after(250, self.quit_app)
        else:
            self.destroy()
