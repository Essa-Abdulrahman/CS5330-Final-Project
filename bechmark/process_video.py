"""Generate raw and smoothed facial-tracking benchmark CSV files.

Each output CSV contains one row per video frame:
    frame, t, detected, infer_ms, <52 ARKit channels>

Raw tracker outputs are saved before smoothing. Undetected frames have
empty channel values. Smoothed outputs are generated independently for
each requested smoothing coefficient.

Directory defaults and tracker settings come from bench_common.py.
MediaPipe model settings are loaded from the shared mocap configuration.
"""

import csv
import os
import sys
import time
import glob
import cv2
import numpy as np


from bench_common import (
    VIDEO_DIR,
    LOG_DIR,
    TRACKERS,
    ALPHA,
    DEFAULT_SMOOTH_ALPHA,
    FPS,
)

from mocap_common import BASE_DIR, CHANNELS, load_config
from smoothing import ExponentialSmoother


# Load the same configuration used by the live capture scripts.
CONFIG = load_config()

# Keep the CSV column order consistent across all trackers and runs.
HEAD = ["frame", "t", "detected", "infer_ms"] + list(CHANNELS)

def smooth_rows(rows, alpha=0.45):
    """Apply exponential smoothing to detected facial-expression values.

    Args:
        rows: Raw tracker results containing frame index, detection
            status, inference time, and ARKit channel values.
        alpha: Exponential smoothing coefficient.

    Returns:
        List of smoothed tracker results.

    The smoother is reset after an undetected frame to prevent
    previous facial-expression values from influencing a new
    detection segment.
    """
    smoother = ExponentialSmoother(alpha)
    smoothed_rows = []
    for i, det, ms, shapes in rows:
        if det:
            smoothed_shapes = smoother.update_dict(shapes)
            smoothed_rows.append((i, True, ms, smoothed_shapes))
        else:
            # Keep undetected frames empty
            smoothed_rows.append((i, False, ms, {}))
            # Reset to avoid carrying old values
            smoother.reset()
    return smoothed_rows

def video_info(path):
    """Read video metadata.

    Args:
        path: Input video path.

    Returns:
        Tuple containing FPS, frame count, width, and height.

    A fallback FPS is used when video metadata is invalid because
    timestamps are required for consistent benchmark processing.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit("Cannot open video: %s" % path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 240:
        fps = 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


def frames(path):
    """Read video frames and yield their zero-based indices.

    Args:
        path: Input video path.

    Yields:
        Tuple containing frame index and decoded video frame.

    The capture is released even if processing stops before the
    entire video has been decoded.
    """
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield i, f
        i += 1
    cap.release()


def write(path, fps, rows):
    """Write raw or smoothed tracker results to a CSV file.

    Args:
        path: Destination CSV path.
        fps: Video frame rate used to calculate timestamps.
        rows: Tracker results containing facial-expression channels.

    Undetected frames are written with empty channel cells rather
    than zeros so missing detections are not confused with actual
    zero-valued facial-expression measurements.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        for i, det, ms, shapes in rows:
            vals = ([("%.5f" % shapes.get(c, 0.0)) for c in CHANNELS]
                    if det else [""] * len(CHANNELS))
            w.writerow([i, "%.4f" % (i / fps), int(det),
                        "" if ms is None else "%.2f" % ms] + vals)
    print("  wrote", path)


def run_mediapipe(video, fps, total):
    """Run MediaPipe Face Landmarker on a video.

    Args:
        video: Input video path.
        fps: Video frame rate.
        total: Expected frame count for progress reporting.

    Returns:
        List of raw detection results with ARKit-compatible channels.

    Strictly increasing timestamps are required by MediaPipe VIDEO
    running mode, so timestamps are adjusted when rounding produces
    duplicate millisecond values.
    """
    import mediapipe as mp
    mpc = CONFIG["mediapipe"]
    model = os.path.join(BASE_DIR, mpc["model_path"])
    if not os.path.exists(model):
        raise SystemExit("MediaPipe model missing: " + model)
    vis = mp.tasks.vision
    opts = vis.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model),
        running_mode=vis.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=mpc["detection_confidence"],
        min_face_presence_confidence=mpc["presence_confidence"],
        min_tracking_confidence=mpc["tracking_confidence"],
        output_face_blendshapes=True)
    rows, last = [], -1
    with vis.FaceLandmarker.create_from_options(opts) as lm:
        for i, frame in frames(video):
            ts = max(int(i * 1000.0 / fps), last + 1)
            last = ts
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t0 = time.perf_counter()
            res = lm.detect_for_video(img, ts)
            ms = (time.perf_counter() - t0) * 1000
            if res.face_blendshapes and res.face_landmarks:
                s = {c.category_name: float(np.clip(c.score, 0, 1)) for c in res.face_blendshapes[0]}
                rows.append((i, True, ms, s))
            else:
                rows.append((i, False, ms, {}))
            if i % 100 == 0:
                print("  mediapipe frame %d/%d" % (i, total), end="\r")
    return rows


def run_openseeface(video, fps, total, w, h):
    """Run OpenSeeFace tracking on a video.

    Args:
        video: Input video path.
        fps: Video frame rate.
        total: Expected frame count for progress reporting.
        w: Video frame width.
        h: Video frame height.

    Returns:
        List of raw detection results converted to ARKit channels.

    Tracker configuration and feature conversion are obtained from
    the existing OpenSeeFace capture module to maintain consistency
    with the live tracking implementation.
    """
    import face_capture_openseeface as osf
    Tracker = osf.import_tracker()
    cfg = osf.OSF
    tracker = Tracker(w, h, model_type=cfg.get("model_type", 3),
                      max_threads=cfg.get("max_threads", 4),
                      threshold=cfg.get("threshold"),
                      max_feature_updates=cfg.get("max_feature_updates", 900),
                      silent=True)
    gain = osf.get_gain()
    rows = []
    for i, frame in frames(video):
        t0 = time.perf_counter()
        faces = tracker.predict(frame)
        ms = (time.perf_counter() - t0) * 1000
        face = next((f for f in faces if f.success), None)
        if face is not None:
            rows.append((i, True, ms, osf.features_to_blendshapes(face.current_features or {}, gain)))
        else:
            rows.append((i, False, ms, {}))
        if i % 100 == 0:
            print("  openseeface frame %d/%d" % (i, total), end="\r")
    return rows


def main():
    """Run configured trackers and generate benchmark CSV files.

    Videos are processed in sorted filename order. Each tracker
    processes the same input videos, and raw outputs are saved
    before generating the corresponding smoothed outputs.
    """
    benchmark_dir = VIDEO_DIR
    trackers = TRACKERS
    out_dir = LOG_DIR
    videos = sorted(glob.glob(os.path.join(benchmark_dir, "*.mp4")))
   
    print("Found %d videos in benchmark directory." % len(videos))
    for video_idx, video in enumerate(videos, 1):
        name = os.path.splitext(os.path.basename(video))[0]
        fps, n, w, h = video_info(video)
        cap = cv2.VideoCapture(video)
        ok, f0 = cap.read()
        cap.release()
    
        if ok:
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, name + "_frame0.jpg"), f0)
            print("First frame saved to %s (check the face is upright)" % os.path.join(out_dir, name + "_frame0.jpg"))
        print("%s: %dx%d, %.2f fps, ~%d frames" % (video, w, h, fps, n))
        for tr in trackers:
            print(tr)
            if tr == "mediapipe":
                rows = run_mediapipe(video, fps, n)
            elif tr == "openseeface":
                rows = run_openseeface(video, fps, n, w, h)
            else:
                raise RuntimeError("Unsupported tracker: " + tr)
            if len(rows) != n:
                raise RuntimeError("%s: expected %d frames, got %d" % (tr, n, len(rows)))
            if [r[0] for r in rows] != list(range(n)):
                raise RuntimeError("%s: frame index mismatch" % tr)
            det = sum(1 for r in rows if r[1])
            print("  %d frames, face found in %d (%.1f%%)" % (len(rows), det, 100.0 * det / max(len(rows), 1)))
            raw_path = os.path.join(out_dir, "%s_%s_raw.csv" % (name, tr))
            write(raw_path, fps, rows)

            for a in ALPHA:
                smoothed_rows = smooth_rows(rows, alpha=a)
                smooth_path = os.path.join(out_dir, "%s_%s_alpha%.1f_smoothed.csv" % (name, tr, a))
                write(smooth_path, fps, smoothed_rows)
                print("  Smoothing alpha:", a)
            print("  RAW and SMOOTHED files saved.")

if __name__ == "__main__":
    main()
