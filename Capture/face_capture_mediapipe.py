"""Live facial capture using MediaPipe Face Landmarker.

Extracts 52 facial blendshapes and sends normalized facial tracking
data to Blender or Unity through the shared UDP protocol.

All paths and tracking parameters are loaded from config.json.

Run:
    python face_capture_mediapipe.py

Controls:
    C = Recalibrate
    Q or ESC = Quit
"""


from os import link
from platform import processor

import cv2
import mediapipe as mp
import numpy as np
import json
import time

# import socket
# import uuid
# from platform import processor

from mocap_common import (
    BASE_DIR,
    MocapLink,
    MocapProcessor,
    load_config,
)

# CONFIGURATION
# ==========================================
CONFIG = load_config()

CAMERA = CONFIG["camera"]
MP_CONFIG = CONFIG["mediapipe"]
NETWORK = CONFIG["network"]
TRACKING = CONFIG["tracking"]
DISPLAY = CONFIG["display"]
OUTPUT = CONFIG["output"]

CAMERA_INDEX=CAMERA["index"]
FRAME_WIDTH=CAMERA["width"]
FRAME_HEIGHT=CAMERA["height"]

MODEL_PATH = BASE_DIR / MP_CONFIG["model_path"]
OUTPUT_FILE = BASE_DIR / OUTPUT["file"]

# MEDIAPIPE SETUP
# ==========================================

def create_landmarker_options():
    """Create MediaPipe Face Landmarker configuration.

    VIDEO mode is used because frames arrive continuously from a
    webcam. Blendshape output is enabled for facial expression tracking.
    """
    return mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=MP_CONFIG["num_faces"],
        min_face_detection_confidence=(
            MP_CONFIG["detection_confidence"]
        ),
        min_face_presence_confidence=(
            MP_CONFIG["presence_confidence"]
        ),
        min_tracking_confidence=(
            MP_CONFIG["tracking_confidence"]
        ),
        output_face_blendshapes=True,
    )

# BLENDSHAPE EXTRACTION
# ==========================================
def extract_blendshapes(result):
    """Extract normalized facial blendshapes from a MediaPipe result.

    Args:
        result: MediaPipe FaceLandmarkerResult.

    Returns:
        Dictionary mapping blendshape names to values in [0, 1].
        Returns an empty dictionary if no blendshapes are available.
    """
    blendshapes = {}

    if not result.face_blendshapes:
        return blendshapes

    for category in result.face_blendshapes[0]:

        name = category.category_name
        score = float(category.score)
        blendshapes[name] = float(np.clip(score, 0.0, 1.0))

    return blendshapes


# CONTROL EXTRACTION
# ==========================================
def extract_controls(result, processor):
    """Extract and process facial controls from a tracking result.

    Args:
        result: MediaPipe FaceLandmarkerResult.
        processor: Shared MocapProcessor instance.

    Returns:
        Processed facial controls, or None if no face is detected.
    """
    if not result.face_landmarks:
        return None
    if not result.face_blendshapes:
        return None
    
    # Extract MediaPipe blendshapes
    # --------------------------------------
    blendshapes = extract_blendshapes(result)
    if not blendshapes:
        return None

    return processor.process(blendshapes)


# VISUALIZATION
# ==========================================
def draw_controls(frame, controls):
    """Draw facial expression values and calibration status.

    Two columns are used to keep all 52 blendshape values readable
    within the camera preview.
    """
    if controls is None:
        cv2.putText(frame, "NO FACE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return frame

    blendshapes = controls["blendshapes"]
    
    # Title
    # --------------------------------------
    cv2.putText(frame, "FACIAL EXPRESSION MOCAP", (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    status = ("CALIBRATED" if controls["calibrated"] else "CALIBRATING...")
    cv2.putText(frame, status, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # Blendshape values
    # --------------------------------------
    items = sorted(blendshapes.items())
    column_size = 26
    left_column = items[:column_size]
    right_column = items[column_size:]
    start_y = 90
    line_height = 19

    # Left column
    for index, (name, value) in enumerate(left_column):
        y = start_y + index * line_height
        cv2.putText(frame, f"{name}: {value:.3f}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    # Right column
    column_x = frame.shape[1] // 2
    for index, (name, value) in enumerate(right_column):
        y = start_y + index * line_height
        cv2.putText(frame, f"{name}: {value:.3f}", (column_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    return frame

# MAIN APPLICATION
# ==========================================
def main():

    if not MODEL_PATH.is_file():
        print(f"ERROR: Face model not found: {MODEL_PATH}")
        return
    
    processor = MocapProcessor(TRACKING)
    cap = None
    link = None

    try:
        # Camera initialization
        # --------------------------------------
        backend = (cv2.CAP_DSHOW if CAMERA.get("backend") == "DSHOW" else cv2.CAP_ANY)
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)

        if not cap.isOpened():
            print("ERROR: Could not open camera.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        # UDP initialization
        # --------------------------------------
        link = MocapLink(NETWORK, source="mediapipe")

        options = create_landmarker_options()

        start_time = time.perf_counter()
        last_timestamp = -1
        last_save_time = 0.0
        print("--------------------------------")
        print("FACIAL MOCAP CAPTURE")
        print("--------------------------------")
        print("UDP:", NETWORK["ip"], NETWORK["port"])
        print("Blendshapes: 52")
        print("C = Recalibrate")
        print("Q = Quit")
        print("--------------------------------")

        with mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:
            while True:
                # Capture frame
                # ----------------------------------
                success, frame = cap.read()

                if not success:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)                
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp = int((time.perf_counter() - start_time) * 1000)

                # MediaPipe requires strictly increasing timestamps.
                if timestamp <= last_timestamp:
                    timestamp = last_timestamp + 1

                last_timestamp = timestamp
                result = landmarker.detect_for_video(mp_image, timestamp)
                controls = extract_controls(result, processor)
                now = time.perf_counter()

                if link.poll_commands():
                    processor.recalibrate()
                    print("REMOTE RECALIBRATION REQUESTED")
                
                link.send(controls)

                # DISPLAY
                # ----------------------------------
                display = (cv2.flip(frame, 1) if DISPLAY["mirror_preview"] else frame.copy())

                if controls is not None:
                    if DISPLAY["show_controls"]:
                        draw_controls(display, controls)

                    if DISPLAY["show_landmarks"]:

                        h, w = display.shape[:2]

                        for landmark in result.face_landmarks[0]:
                            x = int((1.0 - landmark.x if DISPLAY["mirror_preview"] else landmark.x) * w)
                            y = int(landmark.y * h)

                            cv2.circle(display, (x, y), 1, (0, 255, 0), -1)

                    # Save diagnostic data.
                    # ----------------------------------
                    if (OUTPUT["save_json"] and OUTPUT["save_hz"] > 0 and now - last_save_time >= 1.0 / OUTPUT["save_hz"]):
                        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
                        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                            json.dump(controls, f, indent=2)
                        last_save_time = now

                else:
                    cv2.putText(display, "NO FACE DETECTED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                cv2.imshow("Facial Mocap Capture", display)

                key = cv2.waitKey(1) & 0xFF

                # LOCAL RECALIBRATION
                # ----------------------------------
                if key == ord("c"):
                    processor.recalibrate()
                    print("RECALIBRATION STARTED")

                if key == ord("q") or key == 27:
                    break

    except Exception as error:
        print("CAPTURE ERROR:", error)

    finally:
        if cap is not None: cap.release()
        if link is not None: link.close()
        cv2.destroyAllWindows()
        print("Capture application stopped.")

if __name__ == "__main__":
    print("Camera width:", FRAME_HEIGHT)
    print("Camera height:", FRAME_WIDTH)
    print("Camera index:", CAMERA_INDEX)
    main()