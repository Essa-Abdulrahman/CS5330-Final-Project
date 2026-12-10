"""Generate facial blendshape comparison graphs.

Loads facial tracking CSV recordings, compares MediaPipe and
OpenSeeFace blendshape values, generates individual feature plots,
and packages the resulting graphs into a ZIP archive.

Input paths, output paths, and plotting parameters are loaded
from config.json.

Run:
    python generate_graphs.py
"""

import re
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# PATH CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent

INPUT_FOLDER = BASE_DIR / "logs" / "video"
OUTPUT_FOLDER = BASE_DIR / "graphs"

# PLOT CONFIGURATION
# ==========================================
FIGURE_WIDTH = 13
FIGURE_HEIGHT = 6
DPI = 300
LINE_WIDTH = 1.8
LINE_ALPHA = 0.85

Y_MIN = 0
Y_MAX = 1

GRID_ALPHA = 0.3
LEGEND_FONTSIZE = 8

# BLENDSHAPE FEATURES
# ==========================================
features = [
  "browDownLeft", "browDownRight",
  "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
  "eyeBlinkLeft", "eyeBlinkRight",
  "eyeLookDownLeft", "eyeLookDownRight",
  "eyeLookInLeft", "eyeLookInRight",
  "eyeLookOutLeft", "eyeLookOutRight",
  "eyeLookUpLeft", "eyeLookUpRight",
  "eyeSquintLeft", "eyeSquintRight",
  "eyeWideLeft", "eyeWideRight",
  "jawForward", "jawLeft", "jawOpen", "jawRight",
  "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
  "mouthFrownLeft", "mouthFrownRight",
  "mouthFunnel", "mouthLeft",
  "mouthLowerDownLeft", "mouthLowerDownRight",
  "mouthPressLeft", "mouthPressRight",
  "mouthPucker", "mouthRight",
  "mouthRollLower", "mouthRollUpper",
  "mouthShrugLower", "mouthShrugUpper",
  "mouthSmileLeft", "mouthSmileRight",
  "mouthStretchLeft", "mouthStretchRight",
  "mouthUpperUpLeft", "mouthUpperUpRight",
  "noseSneerLeft", "noseSneerRight",
  "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
  "tongueOut"
]


# PLOT STYLES
# ==========================================
MODEL_COLORS = {
    "mediapipe": "blue",
    "openseeface": "red"
}
ALPHA_STYLES = {
    "raw": "-",
    "alpha0.2": "--",
    "alpha0.5": "-.",
    "alpha0.7": ":"
}

# FILE LOADING
# ==========================================
def parse_filename(filename):
    """Extract recording information from a CSV filename.

    Supports standard recording names and recorded-face filenames.

    Args:
        filename: CSV filename.

    Returns:
        Dictionary containing recording name, model, alpha,
        method, and recording number, or None if unmatched.
    """
    patterns = [
        (
            r"(?P<name>.+?)_"
            r"(?P<number>\d+)_"
            r"(?P<model>mediapipe|openseeface)_"
            r"(?:(?P<alpha>alpha[\d.]+)_)?"
            r"(?P<method>raw|smoothed)\.csv$"
        ),
        (
            r"(?P<name>recorded_face|recoreded_face)_"
            r"(?P<model>mediapipe|openseeface)"
            r"(?:_(?P<alpha>alpha[\d.]+))?"
            r"(?:_(?P<method>raw|smoothed))?\.csv$"
        )
    ]

    for pattern in patterns:
        match = re.match(pattern, filename, re.IGNORECASE)
        if match:
            return match.groupdict()
    return None

def load_recordings():
    """Load CSV recordings and group them by recording name.

    Tab-separated files are also supported when a CSV read
    produces only one column.

    Returns:
        Dictionary containing grouped recording metadata and dataframes.
    """
    datasets = {}

    for file_path in sorted(INPUT_FOLDER.glob("*.csv")):
        filename = file_path.name
        info = parse_filename(filename)
        if not info:
            print("Skipped:", filename)
            continue
        name = info["name"]
        number = info.get("number") or ""
        model = info["model"].lower()

        # Use the smoothing factor when available; otherwise
        # identify the recording by its raw or smoothed method.
        alpha = (info.get("alpha") or info.get("method") or "raw").lower()
        group = f"{name}_{number}" if number else name

        try:
            df = pd.read_csv(file_path)

            if len(df.columns) < 2:
                df = pd.read_csv(file_path, sep="\t")

            df.columns = df.columns.str.strip()

            # Generate a frame index when recordings do not contain
            # timestamps, allowing them to be plotted consistently.
            if "t" not in df.columns:
                df["t"] = range(len(df))

            datasets.setdefault(group, []).append({
                "filename": filename,
                "model": model,
                "alpha": alpha,
                "data": df
            })

            print("Loaded:", filename, "->", group)
        except (OSError, ValueError, pd.errors.ParserError) as error:
            print("Error:", filename, error)
    print("\nTotal groups:", len(datasets))
    return datasets

# GRAPH GENERATION
# ==========================================
def generate_graphs(datasets):
    """Generate one comparison graph for each available feature.

    Each recording group receives its own output directory.
    Features missing from all recordings in a group are skipped.
    """
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for group, recordings in datasets.items():
        group_folder = OUTPUT_FOLDER / group
        group_folder.mkdir(parents=True, exist_ok=True)

        print("Generating:", group)

        for feature in features:

            plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
            plotted = False
            for item in recordings:
                df = item["data"]
                if feature not in df.columns:
                    continue
                model = item["model"]
                alpha = item["alpha"]

                plt.plot(
                    df["t"],
                    df[feature],
                    color=MODEL_COLORS[model],
                    linestyle=ALPHA_STYLES.get(alpha, "-"),
                    linewidth=LINE_WIDTH,
                    label=f"{model} | {alpha}",
                    alpha=LINE_ALPHA
                )

                plotted = True

            if not plotted:
                plt.close()
                continue

            plt.title(f"{group} - {feature}", fontsize=14)
            plt.xlabel("Time (seconds)")
            plt.ylabel("Blendshape Value")
            plt.ylim(Y_MIN, Y_MAX)
            plt.grid(alpha=GRID_ALPHA)
            plt.legend(fontsize=LEGEND_FONTSIZE, loc="best")
            plt.tight_layout()

            output_file = group_folder / f"{feature}.png"

            plt.savefig(output_file, dpi=DPI, bbox_inches="tight")
            plt.close()
    print("\nAll graphs generated!")

def main():
    """Load recordings and generate individual feature graphs."""
    if not INPUT_FOLDER.is_dir():
        print(f"ERROR: Input folder not found: {INPUT_FOLDER}")
        return

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    datasets = load_recordings()
    if not datasets:
        print("ERROR: No valid recordings found.")
        return
    
    generate_graphs(datasets)
    print(f"Graphs saved to: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()