"""Shared configuration and utilities for benchmark scripts."""

import csv
import os
import re
import sys

import numpy as np

# ============================================================
# PROJECT DIRECTORIES
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BENCH_DIR)
CAPTURE_DIR = os.path.join(PROJECT_DIR, "Capture")

VIDEO_DIR = os.path.join(BENCH_DIR, "Recording")
LOG_DIR = os.path.join(BENCH_DIR, "logs", "video")
OUT_DIR = os.path.join(BENCH_DIR, "logs", "analysis")

MEDIAPIPE_DIR = os.path.join(CAPTURE_DIR, "mediapipe")
OPENSEEFACE_DIR = os.path.join(CAPTURE_DIR, "OpenSeeFace")

for path in (CAPTURE_DIR, BENCH_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

# ============================================================
# TRACKER CONFIGURATION
TRACKERS = ["mediapipe", "openseeface"]
ALPHA = [0.2, 0.45, 0.7]
DEFAULT_SMOOTH_ALPHA = 0.45
FPS = 30

# ============================================================
# BENCHMARK SETTINGS
SPIKE_THR = 0.15
Q_WIN = 9
MIN_RANGE = 0.01

NEUTRAL_START = 2.0
NEUTRAL_END = 7.0

RESPONSE_THRESHOLD = 0.15

# ============================================================
# DIRECTORY VALIDATION
def validate_directories(
    require_videos=False,
    require_logs=False,
    require_models=False
):
    """Validate only the directories required by the selected task."""

    required = {
        "Capture": CAPTURE_DIR,
        "Recording": VIDEO_DIR,
    }

    if require_models:
        required.update({
            "MediaPipe models": MEDIAPIPE_DIR,
            "OpenSeeFace models": OPENSEEFACE_DIR,
        })

    if require_logs:
        required["Video logs"] = LOG_DIR

    for name, path in required.items():
        if not os.path.isdir(path):
            raise RuntimeError(
                "{} directory not found: {}".format(name, path)
            )

    if require_videos:
        videos = [
            f for f in os.listdir(VIDEO_DIR)
            if f.lower().endswith(".mp4")
        ]

        if not videos:
            raise RuntimeError(
                "No MP4 videos found in {}".format(VIDEO_DIR)
            )

    if require_logs and not any(
        f.lower().endswith(".csv") for f in os.listdir(LOG_DIR)
    ):
        raise RuntimeError(
            "No benchmark CSV files found in {}".format(LOG_DIR)
        )


def ensure_output_dirs():
    """Create benchmark output directories when necessary."""

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# CONFIGURATION HELPERS
def config_label(alpha):
    """Return the filename-independent smoothing label."""

    return "raw" if alpha is None else "a%g" % alpha


def find_runs(log_dir=LOG_DIR):
    """Find generated CSV runs.

    Returns:
        Dictionary keyed by (video, tracker, alpha).
        Raw runs use alpha=None.
    """

    if not os.path.isdir(log_dir):
        raise RuntimeError(
            "Log directory does not exist: {}".format(log_dir)
        )

    pattern = re.compile(
        r"^(?P<video>.+)_(?P<tracker>mediapipe|openseeface)_"
        r"(?:(?P<raw>raw)|alpha(?P<a>\d\.\d)_smoothed)\.csv$"
    )

    alpha_by_token = {
        "%.1f" % alpha: alpha for alpha in ALPHA
    }

    runs = {}

    for filename in sorted(os.listdir(log_dir)):
        match = pattern.match(filename)

        if not match:
            continue

        if match.group("raw"):
            alpha = None
        else:
            token = match.group("a")
            alpha = alpha_by_token.get(token)

            if alpha is None:
                continue

        key = (
            match.group("video"),
            match.group("tracker"),
            alpha
        )

        runs[key] = os.path.join(log_dir, filename)

    return runs


# ============================================================
# CSV HELPERS
def load_csv(path):
    """Load benchmark CSV output into NumPy arrays."""

    with open(path, newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f))

    if not reader:
        raise ValueError("Empty CSV file: {}".format(path))

    header, rows = reader[0], reader[1:]
    column_indices = {name: i for i, name in enumerate(header)}

    def col(name):
        if name not in column_indices:
            raise ValueError(
                "Missing column '{}' in {}".format(name, path)
            )

        index = column_indices[name]

        return np.array([
            float(row[index]) if row[index] != "" else np.nan
            for row in rows
        ])

    channels = header[4:]

    return {
        "t": col("t"),
        "det": col("detected") > 0.5,
        "ms": col("infer_ms"),
        "x": {channel: col(channel) for channel in channels},
    }


def write_csv(path, header, rows):
    """Write benchmark results to a CSV file."""

    os.makedirs(
        os.path.dirname(os.path.abspath(path)),
        exist_ok=True
    )

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print("wrote", path)


# ============================================================
# ANALYSIS HELPERS
def segments(det, min_len=5):
    """Return contiguous detected segments as (start, end) pairs."""

    output = []
    start = None

    for i, detected in enumerate(list(det) + [False]):
        if detected and start is None:
            start = i

        elif not detected and start is not None:
            if i - start >= min_len:
                output.append((start, i))

            start = None

    return output


def fill(x):
    """Fill missing signal values using linear interpolation.

    Linear interpolation preserves continuity between valid samples,
    allowing downstream smoothing filters to operate without NaN gaps.

    If fewer than two valid samples exist, return a zero-filled
    array because interpolation is not sufficiently defined.
    """
    valid = np.isfinite(x)

    if valid.sum() < 2:
        return np.zeros_like(x)

    return np.interp(
        np.arange(len(x)),
        np.where(valid)[0],
        x[valid]
    )


def table(rows, header, widths=None):
    """Print a left-aligned text table."""

    if not rows:
        print("No results available.")
        return

    columns = list(zip(*([header] + rows)))

    widths = widths or [
        max(len(str(value)) for value in column) + 2
        for column in columns
    ]

    print("".join(
        str(value).ljust(width)
        for value, width in zip(header, widths)
    ))

    for row in rows:
        print("".join(
            str(value).ljust(width)
            for value, width in zip(row, widths)
        ))
