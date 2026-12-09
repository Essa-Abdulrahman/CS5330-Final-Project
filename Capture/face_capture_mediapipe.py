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

import cv2
import mediapipe as mp
import numpy as np
import json
import time

#import socket
#import uuid

from mocap_common import (
    BASE_DIR,
    MocapLink,
    MocapProcessor,
    clip01,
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
def extract_controls(result):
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
    # Calibration
    # --------------------------------------
    if not calibration.calibrated:
        calibration.add_sample(blendshapes)

    # Remap so the neutral face reads 0 (set apply_neutral=false in
    # config.json to send raw MediaPipe values instead).
    if TRACKING.get("apply_neutral", True):
        blendshapes = calibration.apply(blendshapes)

    # Smooth expressions
    # --------------------------------------
    blendshapes = expression_smoother.update_dict(blendshapes)
    
    # Return facial tracking data
    # --------------------------------------

    return {
        "faceDetected": True,
        "calibrated": calibration.calibrated,
        "blendshapes": blendshapes,
        "neutralBlendshapes": calibration.get_neutral()
    }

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

# RECALIBRATION / REMOTE COMMANDS
# ==========================================
def recalibrate():
    calibration.reset()
    expression_smoother.reset()
    print("\nFACIAL RECALIBRATION STARTED\n")

def poll_remote_commands(control_socket):
    """Drain pending Blender commands. Returns True if a
    recalibration was requested."""

    recalibrated = False

    while True:

        try:
            data, _ = control_socket.recvfrom(1024)

        except BlockingIOError:
            break

        except OSError as error:
            # Windows reports ICMP "port unreachable" here; ignore.
            print("Control socket error:", error)
            break

        try:
            command = json.loads(data.decode("utf-8"))

        except ValueError as error:
            print("Bad control command:", error)
            continue

        if (isinstance(command, dict) and command.get("command") == "calibrate"):
            recalibrate()
            recalibrated = True

    return recalibrated


# ==========================================
# MAIN APPLICATION
# ==========================================
def main():

    if not os.path.exists(MODEL_PATH):
        print("ERROR: Face model not found.")
        return
    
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
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # Blender-to-capture control channel
    control_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    control_socket.bind(("127.0.0.1", 9011))
    control_socket.setblocking(False)

    # Application state
    # --------------------------------------
    packet_sequence = 0
    start_time = time.perf_counter()
    next_send_time = 0.0
    last_save_time = 0.0

    print("--------------------------------")
    print("FACIAL MOCAP CAPTURE")
    print("--------------------------------")
    print("UDP:", UDP_IP, UDP_PORT)
    print("Session:", SESSION_ID)
    print("Blendshapes: 52")
    print("C = Recalibrate")
    print("Q = Quit")
    print("--------------------------------")

    try:

        with FaceLandmarker.create_from_options(
            options
        ) as landmarker:
            last_timestamp = -1

            while True:

                # Remote commands from Blender (polled every frame).
                if poll_remote_commands(control_socket):
                    print("REMOTE RECALIBRATION REQUESTED")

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
                controls = extract_controls(result)
                now = time.perf_counter()

                # UDP TRANSMISSION
                # ----------------------------------
                if now >= next_send_time:

                    packet = {
                        "sessionId": SESSION_ID,
                        "sequence": packet_sequence,
                        "timestamp": time.time(),
                        "faceDetected": (controls is not None),
                        **(controls if controls is not None else {})
                    }

                    message = json.dumps(packet, separators=(",", ":")).encode("utf-8")

                    try:
                        udp_socket.sendto(message, (UDP_IP, UDP_PORT))
                        packet_sequence += 1

                    except OSError as error:
                        print("UDP ERROR:", error)

                    next_send_time = (now + SEND_INTERVAL)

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
                    if (OUTPUT["save_json"] and now - last_save_time >= 1.0 / OUTPUT["save_hz"]):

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
                    recalibrate()
                    print("RECALIBRATION STARTED")

                if key == ord("q") or key == 27:
                    break

    except Exception as error:
        print("CAPTURE ERROR:", error)

    finally:
        cap.release()
        udp_socket.close()
        control_socket.close()
        cv2.destroyAllWindows()
        print("Capture application stopped.")


if __name__ == "__main__":
    main()