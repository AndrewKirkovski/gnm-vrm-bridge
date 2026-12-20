"""Convert GNM joint rotations and OpenXR channels to local VRM motion."""

import json
import math
import socket
import time
from pathlib import Path

import cv2
import numpy as np
from pythonosc.osc_bundle_builder import IMMEDIATELY, OscBundleBuilder
from pythonosc.osc_message_builder import OscMessageBuilder

from .models import ROOT
from .tracking import NAMES


def load_profile(name):
    file = ROOT / "profiles" / (name + ".json") if name in ("ARKit", "Basic") else Path(name)
    data = json.loads(file.read_text("utf-8"))
    if not isinstance(data, dict) or not 1 <= len(data) <= 128:
        raise ValueError("A profile needs 1 to 128 named clips")
    for key, channels in data.items():
        if (
            not key
            or len(key) > 80
            or "\0" in key
            or not isinstance(channels, list)
            or not channels
            or not all(c in NAMES for c in channels)
        ):
            raise ValueError(f"Invalid profile entry for {key}")
    return data


def gaze(rotations):
    result = {}
    for side, rotation, sign in zip(("Left", "Right"), rotations, (1, -1), strict=True):
        x = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
        y = sign * math.degrees(math.asin(float(np.clip(-rotation[2, 0], -1, 1))))
        for direction, value in (
            ("Up", -x / 15),
            ("Down", x / 30),
            ("In", -y / 30),
            ("Out", y / 35),
        ):
            result["EyeLook" + direction + side] = value
    return result


class Motion:
    def __init__(self, profile, settings):
        self.profile = load_profile(profile)
        self.arkit = profile == "ARKit"
        self.settings = settings
        self.reset()

    def reset(self):
        self.neutral = None
        self.vector = np.zeros(3)
        self.values = dict.fromkeys(self.profile, 0.0)
        if self.arkit:
            self.values.update(dict.fromkeys(gaze([np.eye(3)] * 2), 0.0))
        if self.settings["ears"]:
            self.values.update({"Ears Up": 0.0, "Ears Back": 0.0})

    def update(self, observation):
        target = {}
        vector = np.zeros(3)
        if observation is not None:
            raw, rot = observation
            head = rot[0] @ rot[1]
            if self.neutral is None:
                self.neutral = (raw, head, rot[2:].copy())
                return self.values, (0.0, 0.0, 0.0, 1.0)
            zero, anchor, eyes = self.neutral
            # Camera coordinates to Unity (reflect Y), relative to neutral.
            basis = np.diag([1.0, -1.0, 1.0])
            delta = basis @ head @ anchor.T @ basis
            vector = cv2.Rodrigues(delta)[0].ravel() * self.settings["sensitivity"]
            vector *= min(1.0, 1.55 / max(1e-8, np.linalg.norm(vector)))
            for key, channels in self.profile.items():
                target[key] = max((raw[c] - zero[c]) / max(0.3, 1 - zero[c]) for c in channels)
            if self.arkit:
                target.update(gaze(rot[2:] @ eyes.transpose(0, 2, 1)))
            if self.settings["ears"]:
                target["Ears Up"] = max(
                    raw[c] - zero[c] for c in ("inner_brow_raiser_l", "inner_brow_raiser_r")
                )
                target["Ears Back"] = max(
                    raw[c] - zero[c] for c in ("brow_lowerer_l", "brow_lowerer_r")
                )
        alpha = 1 - self.settings["smoothing"]
        self.vector += (vector - self.vector) * alpha
        for key, old in self.values.items():
            value = min(1.0, max(0.0, target.get(key, 0.0) * self.settings["strength"]))
            self.values[key] = old + (value - old) * alpha
        angle = np.linalg.norm(self.vector)
        xyz = self.vector * (math.sin(angle / 2) / angle if angle else 0)
        return self.values, (*map(float, xyz), math.cos(angle / 2))


def packet(values, quaternion, tracked):
    bundle = OscBundleBuilder(IMMEDIATELY)

    def add(address, *args):
        msg = OscMessageBuilder(address="/VMC/Ext/" + address)
        for arg in args:
            msg.add_arg(arg)
        bundle.add_content(msg.build())

    add("OK", 1, 3, 0, int(tracked))
    add("T", float(time.monotonic() % 86400))
    add("Bone/Pos", "Head", 0.0, 0.0, 0.0, *quaternion)
    for name, value in values.items():
        add("Blend/Val", name, float(value))
    add("Blend/Apply")
    return bundle.build().dgram


class Sender:
    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.dest = ("127.0.0.1", port)

    def send(self, motion, frame):
        self.sock.sendto(packet(*motion.update(frame), frame is not None), self.dest)

    def close(self, motion):
        try:
            motion.reset()
            self.send(motion, None)
        finally:
            self.sock.close()
