
import bpy
import socket
import json
import time
import os
import importlib.util


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    bpy.data.filepath
)

if not BASE_DIR:
    BASE_DIR = bpy.app.tempdir

MAPPING_PATH = os.path.join(
    BASE_DIR,
    "facial_mapping.json"
)

RIG_PATH = os.path.join(
    BASE_DIR,
    "facial_rig.py"
)

RECORDER_PATH = os.path.join(
    BASE_DIR,
    "animation_recorder.py"
)

HOST = "127.0.0.1"
PORT = 9010

PACKET_TIMEOUT = 0.5

# ==========================================
# LOAD MODULES
# ==========================================

def load_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load module: " + path
        )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


for _path in (MAPPING_PATH, RIG_PATH, RECORDER_PATH):

    if not os.path.exists(_path):

        raise FileNotFoundError(
            _path
            + " not found. Save the .blend next to the "
            "Blender scripts first."
        )

rig_module = load_module(
    "facial_rig_module",
    RIG_PATH
)

recorder_module = load_module(
    "facial_recorder_module",
    RECORDER_PATH
)

# ==========================================
# CLEANUP PREVIOUS INSTANCE
# ==========================================

# Blender runs a text block in a fresh namespace each time, so
# globals() cannot find the previous run. driver_namespace persists.

_previous = bpy.app.driver_namespace.get("facial_mocap_internal")

if _previous:

    try:

        if bpy.app.timers.is_registered(_previous["timer"]):

            bpy.app.timers.unregister(_previous["timer"])

    except Exception:
        pass

    try:

        _previous["socket"].close()

    except Exception:
        pass

# ==========================================
# INITIALIZE RIG
# ==========================================

facial_rig = rig_module.FacialRig(
    MAPPING_PATH
)

record_config = facial_rig.config[
    "recording"
]

facial_recorder = (
    recorder_module.FacialAnimationRecorder(
        fps=record_config["fps"],
        start_frame=record_config["start_frame"]
    )
)

facial_recorder.configure(facial_rig.face)

# ==========================================
# UDP SOCKET
# ==========================================

_face_receiver_socket = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)

_face_receiver_socket.setsockopt(
    socket.SOL_SOCKET,
    socket.SO_REUSEADDR,
    1
)

_face_receiver_socket.bind(
    (HOST, PORT)
)

_face_receiver_socket.setblocking(False)

print("UDP RECEIVER READY:", HOST, PORT)

# ==========================================
# CONNECTION STATE
# ==========================================

last_packet_time = 0.0

last_sequence = -1

current_session = None

face_detected = False

# ==========================================
# PACKET PROCESSING
# ==========================================

def process_packet(packet):

    global last_packet_time
    global last_sequence
    global current_session
    global face_detected

    session = packet.get("sessionId")

    sequence = int(
        packet.get("sequence", -1)
    )

    # Reset sequence tracking when sender restarts.
    if session != current_session:

        current_session = session

        last_sequence = -1

        facial_rig.reset()

        print("New capture session:", session)

    # Ignore old packets from current session.
    if sequence <= last_sequence:
        return

    last_sequence = sequence

    last_packet_time = time.monotonic()

    scene = bpy.context.scene
    scene["face_last_packet"] = time.time()
    scene["face_sequence"] = sequence
    scene["face_session"] = str(session)

    detected = bool(
        packet.get("faceDetected", False)
    )

    face_detected = detected

    scene["face_detected"] = detected

    scene["face_calibrated"] = bool(
        packet.get("calibrated", False)
    )

    if detected:

        facial_rig.update(packet)

        blendshapes = packet.get("blendshapes", {})

        for name, value in blendshapes.items():

            scene["mocap_" + name] = float(value)
        # Record after the character has been updated.
        facial_recorder.record()

    else:

        facial_rig.reset()

# ==========================================
# CONNECTION RESET
# ==========================================

def handle_connection_loss():

    global face_detected
    global last_packet_time

    if face_detected:

        print("FACIAL TRACKING LOST")

    face_detected = False

    bpy.context.scene["face_detected"] = False

    facial_rig.reset()

    # Avoid recording a reset pose as live performance.
    last_packet_time = 0.0

# ==========================================
# RECEIVER TIMER
# ==========================================

def _face_receiver_timer():

    try:

        latest_packet = None

        # Drain queue and process only newest packet.
        while True:

            try:

                data, address = (
                    _face_receiver_socket.recvfrom(
                        65535
                    )
                )

                packet = json.loads(
                    data.decode("utf-8")
                )

                latest_packet = packet

            except BlockingIOError:

                break

            except ValueError:

                # Malformed packet: skip it, keep draining.
                continue

            except ConnectionResetError:

                # Windows UDP quirk; harmless.
                continue

        if latest_packet is not None:

            process_packet(latest_packet)

        # Detect sender or camera disconnection.
        if (
            last_packet_time > 0
            and time.monotonic() - last_packet_time
            > PACKET_TIMEOUT
        ):

            handle_connection_loss()

    except Exception as error:

        # An uncaught exception would silently unregister the timer.
        print("RECEIVER ERROR:", repr(error))

    return 0.01


# ==========================================
# RECORDING COMMANDS
# ==========================================

def start_recording():

    if not face_detected:

        print("Cannot record: No face detected.")

        return

    facial_recorder.start()


def stop_recording():

    facial_recorder.stop()


def toggle_recording():

    facial_recorder.toggle()


# ==========================================
# CALIBRATION STATUS
# ==========================================

def mocap_status():

    scene = bpy.context.scene

    print("--------------------------------")

    print("FACIAL MOCAP STATUS")

    print("--------------------------------")

    print("Face detected:", face_detected)

    print(
        "Calibrated:",
        scene.get("face_calibrated", False)
    )

    print(
        "Sequence:",
        scene.get("face_sequence", -1)
    )

    print(
        "Recording:",
        facial_recorder.recording
    )

    print("Receiver:", HOST, PORT)

    print("--------------------------------")


# ==========================================
# START RECEIVER
# ==========================================

if bpy.app.timers.is_registered(
    _face_receiver_timer
):

    bpy.app.timers.unregister(
        _face_receiver_timer
    )

bpy.app.timers.register(
    _face_receiver_timer,
    first_interval=0.01,
    persistent=True
)

# Share the running receiver with the UI panel.

bpy.app.driver_namespace["facial_mocap_internal"] = {
    "timer": _face_receiver_timer,
    "socket": _face_receiver_socket
}

bpy.app.driver_namespace["facial_mocap"] = {
    "rig": facial_rig,
    "recorder": facial_recorder,
    "start": start_recording,
    "stop": stop_recording
}

print("--------------------------------")

print("FACIAL MOCAP PIPELINE STARTED")

print("--------------------------------")

print("Face:", facial_rig.face)

print("UDP:", HOST, PORT)

print("")

print("Commands:")

print("start_recording()")

print("stop_recording()")

print("toggle_recording()")

print("mocap_status()")

print("--------------------------------")
