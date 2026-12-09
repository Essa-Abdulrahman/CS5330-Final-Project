"""Live facial capture using OpenSeeFace (https://github.com/emilianavt/OpenSeeFace).

Same UDP output as face_capture_mediapipe.py (MediaPipe).

OpenSeeFace does NOT output the 52 ARKit blendshapes. It outputs 14 coarse
features (eyes, eyebrows, mouth open/wide/corners), which are mapped
approximately onto ARKit names below. Expect fewer, coarser expressions
than MediaPipe.

Setup:
    clone/download OpenSeeFace so that  Capture/OpenSeeFace/tracker.py  exists
    (or set "openseeface.path" in config.json)

Run:  python face_capture_openseeface.py [--port 9010]
Keys: C = recalibrate, Q = quit
"""

import sys
import time
import cv2
from pathlib import Path

from mocap_common import (
    BASE_DIR, MocapLink, MocapProcessor, clip01, empty_blendshapes,
    load_config,
)

CONFIG = load_config()
OSF = CONFIG.get("openseeface", {})

def import_tracker():
    """Load the OpenSeeFace tracker from its configured directory.

    Relative paths are resolved against the project directory rather
    than the current working directory, allowing portable execution.
    """
    tracker_path = Path(OSF.get("path", "Capture/OpenSeeFace"))

    if not tracker_path.is_absolute():
        tracker_path = BASE_DIR / tracker_path

    tracker_file = tracker_path / "tracker.py"

    if not tracker_file.is_file():
        raise FileNotFoundError(
            f"OpenSeeFace tracker not found: {tracker_file}\n"
            "Check openseeface.path in config.json."
        )

    # OpenSeeFace is an external dependency, so its directory is added
    # to the module search path instead of copying its source files.
    sys.path.insert(0, str(tracker_path))

    from tracker import Tracker

    return Tracker


def get_gain():
    """Return expression scaling factors with configuration overrides.

    Default gains provide initial mappings; config.json allows users
    to tune individual expressions without editing Python source.
    """
    gain = {
        "blink": 1.0, "eye_wide": 0.5, "jaw": 1.0, "wide": 1.0,
        "pucker": 1.0, "smile": 1.0, "smile_sign": -1.0, "brow": 1.0,
    }
    gain.update(OSF.get("gain", {}))
    return gain


def features_to_blendshapes(feat, gain):
    """Approximate ARKit blendshapes from OpenSeeFace features.

    Feature values are roughly -1..1 relative to the person's own neutral
    (0). Signs for the mouth corners and brows are inferred from the
    source code, so tune them in config.json ("openseeface.gain") if a
    channel moves the wrong way.
    """
    g = lambda k: float(feat.get(k, 0.0))          # noqa: E731
    s = empty_blendshapes()

    for side, key in (("Left", "eye_l"), ("Right", "eye_r")):
        eye = g(key)                                # + open, -1 closed
        s["eyeBlink" + side] = clip01(-eye * gain["blink"])
        s["eyeWide" + side] = clip01(eye * gain["eye_wide"])

    s["jawOpen"] = clip01(g("mouth_open") * gain["jaw"])

    wide = g("mouth_wide")
    s["mouthStretchLeft"] = s["mouthStretchRight"] = clip01(wide * gain["wide"])
    s["mouthPucker"] = clip01(-wide * gain["pucker"])
    s["mouthFunnel"] = s["mouthPucker"] * 0.5

    for side, key in (("Left", "mouth_corner_updown_l"),
                      ("Right", "mouth_corner_updown_r")):
        corner = g(key) * gain["smile_sign"]        # raised corner -> +
        s["mouthSmile" + side] = clip01(corner * gain["smile"])
        s["mouthFrown" + side] = clip01(-corner * gain["smile"])

    for side, key in (("Left", "eyebrow_updown_l"), ("Right", "eyebrow_updown_r")):
        brow = g(key)                               # + raised
        s["browOuterUp" + side] = clip01(brow * gain["brow"])
        s["browDown" + side] = clip01(-brow * gain["brow"])

    s["browInnerUp"] = (s["browOuterUpLeft"] + s["browOuterUpRight"]) / 2.0
    return s


def main():
    """Run the OpenSeeFace facial capture application.

    Initializes the camera, tracker, calibration processor, and UDP
    connection. Captures frames until the user exits.
    """
    Tracker = import_tracker()

    cam = CONFIG["camera"]
    backend = cv2.CAP_DSHOW if cam.get("backend") == "DSHOW" else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam["index"], backend)
    width = OSF.get("width", 640)
    height = OSF.get("height", 480)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("ERROR: Could not read from camera.")
    height, width = frame.shape[:2]

    tracker = Tracker(
        width, height,
        model_type=OSF.get("model_type", 3),
        max_threads=OSF.get("max_threads", 4),
        threshold=OSF.get("threshold"),
        max_feature_updates=OSF.get("max_feature_updates", 900),
        silent=True,
    )

    gain = get_gain()

    processor = MocapProcessor(CONFIG["tracking"])
    link = MocapLink(CONFIG["network"], "openseeface")

    print("OPENSEEFACE CAPTURE ->", link.ip, link.port)
    print("C = Recalibrate, Q = Quit")

    mirror = CONFIG["display"]["mirror_preview"]
    last = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if link.poll_commands():
                processor.recalibrate()
                print("REMOTE RECALIBRATION REQUESTED")

            faces = tracker.predict(frame)

            face = next((f for f in faces if f.success), None)

            controls = None

            if face is not None:
                shapes = features_to_blendshapes(face.current_features or {}, gain)
                controls = processor.process(shapes)
            else:
                # Don't smooth across a tracking gap.
                processor.expression_smoother.reset()

            link.send(controls)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now

            display = cv2.flip(frame, 1) if mirror else frame.copy()
            if face is not None and CONFIG["display"]["show_landmarks"]:
                h, w = display.shape[:2]
                for row in face.lms:
                    # facetracker.py convention: (lms[:,1], lms[:,0])
                    x = int(row[1]); y = int(row[0])
                    if mirror:
                        x = w - x
                    cv2.circle(display, (x, y), 1, (0, 255, 0), -1)

            if controls is None:
                text, color = "NO FACE DETECTED", (0, 0, 255)
            elif not controls["calibrated"]:
                text, color = "CALIBRATING...", (0, 255, 255)
            else:
                e = controls["expressions"]
                text = "jaw %.2f  blinkL %.2f  smileL %.2f" % (
                    e["jawOpen"], e["eyeBlinkLeft"], e["mouthSmileLeft"])
                color = (0, 255, 0)
            cv2.putText(display, "OpenSeeFace  %.0f fps" % fps, (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, text, (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("OpenSeeFace Capture", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("c"):
                processor.recalibrate()
                print("RECALIBRATION STARTED")
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        link.close()
        cv2.destroyAllWindows()
        print("Capture application stopped.")


if __name__ == "__main__":
    main()
