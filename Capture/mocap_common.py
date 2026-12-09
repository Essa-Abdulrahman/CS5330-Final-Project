"""Shared helpers for the alternative capture back-ends
(OpenSeeFace, OpenFace). They emit the same UDP packet format as
face_capture.py (MediaPipe), so Blender and Unity need no changes.
"""

import json
import os
import socket
import time
import uuid

from pathlib import Path
from calibration import FaceCalibration
from smoothing import ExponentialSmoother

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
# The 52 channels the Blender panel / rig expect (same list as the panel).
CHANNELS = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
]

EXPRESSION_NAMES = [
    "jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "mouthSmileLeft",
    "mouthSmileRight", "browInnerUp", "browDownLeft", "browDownRight",
]


def load_config():
    """Load project settings from the config.json file.

    The file is resolved relative to this module so scripts can be
    launched from any working directory.
    """
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def clip01(x):
    """Clamp a float to the range 0..1."""
    return float(min(1.0, max(0.0, x)))


def empty_blendshapes():
    """Create a dictionary containing all 52 channels initialized to zero."""
    return {name: 0.0 for name in CHANNELS}


# ==========================================
# EXPRESSION PROCESSING (no head pose: camera is head-mounted)
# ==========================================

class MocapProcessor:
    """Neutral-face calibration + smoothing -> shared `controls` dict."""

    def __init__(self, tracking_cfg):
        self.calibration = FaceCalibration(tracking_cfg["calibration_frames"])
        self.apply_neutral = tracking_cfg.get("apply_neutral", True)
        self.expression_smoother = ExponentialSmoother(
            tracking_cfg.get("expression_alpha", 0.95))

    def recalibrate(self):
        """Reset neutral calibration and expression smoothing."""
        self.calibration.reset()
        self.expression_smoother.reset()

    def process(self, blendshapes):
        """Calibrate and smooth a facial blendshape dictionary.

        Args:
            blendshapes: Dictionary of facial channel values.

        Returns:
            Dictionary containing calibration state, expressions,
            all blendshapes, and neutral reference values.
        """
        # Copy the input to avoid modifying data owned by the backend.
        cal = self.calibration

        if not cal.calibrated:
            cal.add_sample(blendshapes)

        if self.apply_neutral:
            blendshapes = cal.apply(blendshapes)

        shapes = self.expression_smoother.update_dict(blendshapes)

        return {
            "faceDetected": True,
            "calibrated": cal.calibrated,
            "expressions": {n: shapes.get(n, 0.0) for n in EXPRESSION_NAMES},
            "blendshapes": shapes,
            "neutralBlendshapes": cal.get_neutral(),
        }



# ==========================================
# UDP LINK (same protocol as face_capture.py)
# ==========================================

class MocapLink:
    """Manage UDP transmission and remote recalibration commands."""

    def __init__(self, network_cfg, source, port_override=None):
        """Initialize UDP sockets and transmission settings.

        Args:
            network_cfg: Network settings from config.json.
            source: Name identifying the capture backend.
        """
        self.ip = network_cfg["ip"]
        self.port = port_override or network_cfg["port"]
        self.interval = 1.0 / network_cfg["send_hz"]
        self.source = source
        self.session = str(uuid.uuid4())
        self.sequence = 0
        self.next_send = 0.0

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        # Blender -> capture control channel (calibrate button).
        self.control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.control.bind(("127.0.0.1", 9011))
        self.control.setblocking(False)

    def poll_commands(self):
        """True if Blender asked for recalibration."""
        requested = False
        while True:
            try:
                data, _ = self.control.recvfrom(1024)
            except BlockingIOError:
                break
            except OSError:
                break
            try:
                cmd = json.loads(data.decode("utf-8"))
            except ValueError:
                continue
            if isinstance(cmd, dict) and cmd.get("command") == "calibrate":
                requested = True
        return requested

    def send(self, controls, force=False):
        """Transmit facial tracking data over UDP.

        Args:
            controls: Processed facial tracking dictionary, or None
                when no face is detected.
            force: Send immediately without waiting for the interval.
        """
        now = time.perf_counter()
        if not force and now < self.next_send:
            return
        self.next_send = now + self.interval

        packet = {
            "sessionId": self.session,
            "sequence": self.sequence,
            "timestamp": time.time(),
            "source": self.source,
            "faceDetected": controls is not None,
            **(controls or {}),
        }
        try:
            self.sock.sendto(
                json.dumps(packet, separators=(",", ":")).encode("utf-8"),
                (self.ip, self.port))
            self.sequence += 1
        except OSError as error:
            print("UDP ERROR:", error)

    def close(self):
        """Close UDP transmission and control sockets."""
        self.sock.close()
        self.control.close()
